"""Manage private Kaggle jobs and live dual-T4 serving sessions across multiple Kaggle accounts."""
from . import __version__
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from itertools import count
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
import urllib.error
import urllib.request

from .bench import format_benchmark_table, quick_benchmark
from .common import (
    DEFAULT_SERVED_MODEL_NAME,
    config_path,
    ensure_private_dir,
    read_json,
    request_json,
    validate_http_url,
    write_json,
    write_private_json,
)
from .kaggle_auth import (
    accounts_file_path,
    ensure_kaggle_cli,
    inspect_all_accounts,
    load_accounts,
    pick_best_account,
    run_kaggle,
    validate_token,
)
from .measure import make_vision_test_png
from .package import package, package_serve


SESSION_FILENAME = '.kinfer-session.json'
SERVE_QUEUE_WAIT = 10
DEFAULT_SERVE_MAX_RETRIES = 20

CLOUDFLARE_URL_RE = re.compile(r'^https://[a-z0-9-]+\.trycloudflare\.com$')


def validate_tunnel_url(url):
    """Ensure a tunnel_ready URL matches an allowed Cloudflare Quick Tunnel endpoint."""
    candidate = str(url or '').strip().rstrip('/')
    if CLOUDFLARE_URL_RE.match(candidate):
        return candidate
    raise ValueError(f'Rejected unexpected Cloudflare tunnel URL: {candidate!r}')


def call_kaggle(account, arguments, timeout=120, stop_when=None):
    return run_kaggle(account, arguments, timeout=timeout, stop_when=stop_when)


_DEFAULT_CALL_KAGGLE = call_kaggle


def parse_status(stdout):
    match = re.search(r'has status "([^"]+)"', stdout)
    return match.group(1) if match else None


def resolve_account_owner(account):
    """Look up the authenticated Kaggle username for a numbered account."""
    entry = load_accounts().get(str(account))
    if not entry:
        raise RuntimeError(f'Kaggle account {account} is not configured. Run `kinfer setup`.')
    return validate_token(entry['token'])


def get_status(job):
    handle = f"{job['owner']}/{job['slug']}"
    res = call_kaggle(job['account'], ['kernels', 'status', handle])
    return {'handle': handle, 'status': parse_status(res.stdout),
            'returncode': res.returncode, 'raw': (res.stdout + res.stderr).strip()[-600:]}


def parse_tunnel_ready(log_text):
    """Extract the most recent validated tunnel_ready event and runtime mode from Kaggle logs."""
    latest_tunnel = None
    runtime_mode = None
    for line in log_text.splitlines():
        start = line.find('{')
        if start < 0:
            continue
        try:
            evt = json.loads(line[start:])
        except Exception:
            continue
        if not isinstance(evt, dict):
            continue
        kind = evt.get('event')
        if kind == 'runtime_imported':
            runtime_mode = 'sm75_fork'
        elif kind == 'prebuilt_ready':
            if evt.get('mode') == 'sm75_fork_prebuilt':
                runtime_mode = 'sm75_fork'
            elif runtime_mode is None:
                runtime_mode = 'prebuilt'
        elif kind == 'build_complete':
            runtime_mode = 'sm75_fork_built'
        elif kind == 'tunnel_ready' and evt.get('url'):
            try:
                clean_url = validate_tunnel_url(evt['url'])
            except ValueError:
                continue
            latest_tunnel = {
                **evt,
                'url': clean_url,
                'base_url': clean_url + '/v1',
            }
    return latest_tunnel, runtime_mode


def _default_session_file():
    return accounts_file_path().parent / 'session.json'


def session_file_path(root=None):
    """Return active session file path, preferring user config dir and checking local cwd fallback."""
    default_file = _default_session_file()
    if default_file.exists():
        return default_file
    if root is not None:
        local = Path(root) / SESSION_FILENAME
        if local.exists():
            return local
    return default_file


def load_session(root=None):
    path = session_file_path(root)
    return read_json(path) if path.exists() else None


def _save_session(session, root=None):
    dest = _default_session_file()
    ensure_private_dir(dest.parent)
    write_private_json(dest, session)
    return dest


def push_and_wait_running(root, job_id, queue_wait_seconds=90, max_retries=3, start_attempt=1):
    """Package and push a Kaggle job; if stuck in QUEUED, delete and retry with a fresh slug."""
    jobs = read_json(config_path('jobs.json', root))
    base_job = jobs[job_id]
    last_status = None
    last_raw = ''

    for attempt in range(start_attempt, start_attempt + max_retries):
        suffix = '' if attempt == 1 else f'-r{attempt}'
        title_suffix = '' if attempt == 1 else f' R{attempt}'
        slug = base_job['slug'] + suffix
        title = base_job['title'] + title_suffix
        job = {**base_job, 'slug': slug, 'title': title}
        handle = f"{job['owner']}/{slug}"
        dest = (Path(root) / 'scratch/remote' / f'{job_id}{suffix}') if root else (
            Path(tempfile.gettempdir()) / 'kinfer-remote' / f'{job_id}{suffix}'
        )
        package(root, job_id, dest, slug_override=slug, title_override=title)

        push_res = call_kaggle(
            job['account'],
            ['kernels', 'push', '-p', str(dest), '--accelerator', 'NvidiaTeslaT4'],
            timeout=120,
        )
        if push_res.returncode != 0:
            return {'job': job_id, 'account': job['account'], 'handle': handle, 'attempt': attempt,
                    'status': 'push_failed', 'output': (push_res.stdout + push_res.stderr)[-1200:]}
        deadline = time.monotonic() + queue_wait_seconds
        while time.monotonic() < deadline:
            time.sleep(10)
            st = get_status(job)
            last_status = st['status']
            last_raw = st['raw']
            if last_status and 'RUNNING' in last_status.upper():
                return {'job': job_id, 'account': job['account'], 'handle': handle,
                        'attempt': attempt, 'worker_status': last_status,
                        'push_output': push_res.stdout.strip()[-400:]}
            if last_status and any(x in last_status.upper() for x in ('COMPLETE', 'ERROR', 'CANCEL')):
                return {'job': job_id, 'account': job['account'], 'handle': handle,
                        'attempt': attempt, 'worker_status': last_status, 'raw': last_raw}
        if attempt < start_attempt + max_retries - 1 and last_status and 'QUEUED' in last_status.upper():
            call_kaggle(job['account'], ['kernels', 'delete', handle, '--yes'], timeout=60)
            time.sleep(5)
        elif attempt < start_attempt + max_retries - 1 and last_status is None:
            return {'job': job_id, 'account': job['account'], 'handle': handle,
                    'attempt': attempt, 'worker_status': None, 'raw': last_raw,
                    'push_output': (push_res.stdout + push_res.stderr).strip()[-600:]}
    return {'job': job_id, 'account': base_job['account'], 'handle': handle,
            'attempt': start_attempt + max_retries - 1, 'worker_status': last_status, 'raw': last_raw,
            'note': 'remained_queued'}


def smoke_endpoint(url, api_key=None, model=DEFAULT_SERVED_MODEL_NAME, run_vision=False, timeout=120, launch_start=None):
    """Verify live /health, auth enforcement, /v1/models, streaming chat, and optional vision."""
    base = url.rstrip('/')
    if base.endswith('/v1'):
        base = base[:-3]
    validate_http_url(base + '/health')
    headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}

    def _check_health():
        t0 = time.monotonic()
        h = request_json(base + '/health', timeout=15)
        return h, round((time.monotonic() - t0) * 1000.0, 1)

    def _check_unauth():
        if not api_key:
            return None, None
        probes = [
            ('/v1/models', None, None),
            ('/v1/chat/completions', {'model': model, 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 1}, None),
            ('/v1/messages', {'model': model, 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 1}, {'anthropic-version': '2023-06-01'}),
            ('/completion', {'prompt': 'hi', 'n_predict': 1}, None),
            ('/tokenize', {'content': 'hi'}, None),
            ('/props', None, None),
        ]

        def _probe(entry):
            path, payload, extra_headers = entry
            try:
                if extra_headers:
                    request_json(base + path, payload, timeout=10, headers=extra_headers)
                else:
                    request_json(base + path, payload, timeout=10)
                return path, 'unauthenticated_200', False
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    return path, f'rejected_{exc.code}', True
                if exc.code in (404, 405):
                    return path, f'absent_{exc.code}', True
                return path, f'http_{exc.code}', False
            except Exception as exc:
                return path, f'error:{type(exc).__name__}', path != '/v1/models'

        route_status = {}
        all_enforced = True
        with ThreadPoolExecutor(max_workers=len(probes)) as probe_pool:
            for path, status_label, ok in probe_pool.map(_probe, probes):
                route_status[path] = status_label
                if not ok:
                    all_enforced = False
        return all_enforced, route_status

    def _check_models():
        resp = request_json(base + '/v1/models', timeout=15, headers=headers)
        return [m.get('id') for m in resp.get('data', [])]

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_health = pool.submit(_check_health)
        f_auth = pool.submit(_check_unauth)
        f_models = pool.submit(_check_models)
        health, health_ms = f_health.result()
        auth_rejected, auth_routes = f_auth.result()
        model_ids = f_models.result()

    body = {
        'model': model,
        'messages': [{'role': 'user', 'content': 'Reply with exactly the single word READY.'}],
        'max_tokens': 16,
        'temperature': 0.0,
        'stream': True,
    }
    req = urllib.request.Request(
        validate_http_url(base + '/v1/chat/completions'),
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'User-Agent': f'kinfer/{__version__}', **headers},
    )
    started = time.monotonic()
    first_chunk_s = None
    chunks = 0
    content_parts = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            try:
                evt = json.loads(payload)
            except Exception:
                continue
            delta = ((evt.get('choices') or [{}])[0]).get('delta') or {}
            text = delta.get('content') or ''
            reason = delta.get('reasoning_content') or ''
            if text or reason:
                if first_chunk_s is None:
                    first_chunk_s = time.monotonic() - started
                chunks += 1
                if text:
                    content_parts.append(text)
    total_s = time.monotonic() - started
    result = {
        'url': base,
        'base_url': base + '/v1',
        'health': health,
        'health_ms': health_ms,
        'auth_enforced': auth_rejected,
        **({'auth_routes': auth_routes} if auth_routes is not None else {}),
        'models': model_ids,
        'stream_ok': chunks > 0,
        'stream_chunks': chunks,
        'ttft_s': round(first_chunk_s, 3) if first_chunk_s is not None else None,
        'total_s': round(total_s, 3),
        'reply_preview': ''.join(content_parts).strip()[:160],
    }

    if launch_start is not None and first_chunk_s is not None:
        result['launch_to_first_token_s'] = round(started + first_chunk_s - launch_start, 3)
    if run_vision:
        png_b64 = base64.b64encode(make_vision_test_png()).decode('ascii')
        vbody = {
            'model': model,
            'messages': [{
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': 'How many red squares and blue squares are in this image?'},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{png_b64}'}},
                ],
            }],
            'max_tokens': 512,
            'temperature': 0.0,
        }
        vt0 = time.monotonic()
        vresp = request_json(base + '/v1/chat/completions', vbody, timeout=timeout, headers=headers)
        msg = ((vresp.get('choices') or [{}])[0]).get('message') or {}
        ans = (msg.get('content') or '').strip()
        low = ans.lower()
        result['vision'] = {
            'elapsed_s': round(time.monotonic() - vt0, 3),
            'passed': ('3' in low or 'three' in low) and ('red' in low) and ('blue' in low),
            'reply_preview': ans[:180],
        }
    return result


def _delete_queued(account, handle):
    result = call_kaggle(account, ['kernels', 'delete', handle, '--yes'], timeout=60)
    if result.returncode:
        raise RuntimeError(f'Could not delete queued kernel {handle}. Stopped before resubmitting.')


def launch_kaggle_serve(root=None, preset='fast', account='auto', context=65536,
                        served_model_name=DEFAULT_SERVED_MODEL_NAME, api_key=None, max_hours=8.5,
                        qsa_top_blocks=None, use_sm75_fork=True, build_sm75_fork=False,
                        queue_wait_seconds=SERVE_QUEUE_WAIT, max_retries=0, wait_ready=True,
                        ready_timeout_seconds=900, run_smoke=True, run_vision_smoke=False,
                        progress_cb=None, use_dataset=True, account_infos=None):
    """Launch a private Kaggle dual-T4 serving session with Cloudflare Quick Tunnel + bearer auth."""
    started = time.monotonic()
    if queue_wait_seconds <= 0 or max_retries < 0:
        raise ValueError('Queue wait must be positive and retry limit must be non-negative')
    ensure_kaggle_cli(auto_install=True)
    protocol = read_json(config_path('protocol.json', root))
    fork_exports = ((protocol['runtime_pins']['ninfer'].get('sm75_fork') or {}).get('kaggle_exports') or {})

    race_accounts = []
    auto_mode = (not account or str(account).lower() == 'auto')
    if auto_mode:
        if account_infos is None:
            account_infos = inspect_all_accounts()
        account = pick_best_account(preferred=None, infos=account_infos)
        healthy = sorted(
            [i for i in (account_infos or []) if i.get('ok') and (i.get('gpu_remaining_hours') or 0) >= 2.0],
            key=lambda x: (x['account'] == str(account), x.get('gpu_remaining_hours') or -1.0),
            reverse=True,
        )
        race_accounts = [(str(i['account']), i['username']) for i in healthy[:2]]
    account = str(account)
    owner = next((i['username'] for i in account_infos or [] if i['account'] == account and i.get('ok')), None)
    if not owner:
        owner = resolve_account_owner(account)
    if not race_accounts:
        race_accounts = [(account, owner)]

    use_dataset = bool(use_dataset and use_sm75_fork and protocol.get('serve_dataset'))
    kernel_sources = []
    if not use_dataset and use_sm75_fork and not build_sm75_fork and account in fork_exports:
        export_handle = fork_exports[account]
        if export_handle.startswith(owner + '/'):
            kernel_sources.append(export_handle)

    session_key = api_key or os.environ.get('KINFER_API_KEY') or f'sk-kinfer-{secrets.token_urlsafe(24)}'
    tag = time.strftime('%m%d%H%M%S') + secrets.token_hex(2)
    base_slug = f'kinfer-serve-{preset}-{tag}'
    base_title = f'Kinfer Serve {preset.capitalize()} {tag}'

    running_handle = None
    running_slug = None
    loser_cleanup_thread = None
    loser_cleanup_errors = []
    try:
        with tempfile.TemporaryDirectory(prefix='kinfer-serve-pkg-') as tmpdir:
            def _push_candidate(cand_acc, cand_owner, slug, title):
                handle = f'{cand_owner}/{slug}'
                dest = Path(tmpdir) / f'{cand_acc}-{slug}'
                cand_ks = []
                if not use_dataset and use_sm75_fork and not build_sm75_fork and cand_acc in fork_exports:
                    exp = fork_exports[cand_acc]
                    if exp.startswith(cand_owner + '/'):
                        cand_ks.append(exp)
                package_serve(
                    root, account=cand_acc, owner=cand_owner, slug=slug, title=title, destination=dest,
                    preset=preset, context=context, served_model_name=served_model_name,
                    api_key=session_key, max_hours=max_hours, qsa_top_blocks=qsa_top_blocks,
                    kernel_sources=cand_ks, build_sm75_fork=build_sm75_fork, use_dataset=use_dataset,
                )
                delay = 60
                while True:
                    push_res = call_kaggle(
                        cand_acc, ['kernels', 'push', '-p', str(dest), '--accelerator', 'NvidiaTeslaT4'],
                        timeout=120,
                    )
                    if push_res.returncode == 0:
                        break
                    err_txt = push_res.stdout + push_res.stderr
                    if '429 Client Error' not in err_txt:
                        raise RuntimeError(f'Kaggle push failed for {handle}:\n{err_txt[-1200:]}')
                    if progress_cb:
                        progress_cb(f'Kaggle rate limited the push. Retrying in {delay}s...')
                    time.sleep(delay)
                    delay = min(300, delay * 2)
                omitted = use_dataset and 'not valid dataset sources' in (push_res.stdout + push_res.stderr).lower()
                return {'account': cand_acc, 'owner': cand_owner, 'slug': slug, 'handle': handle,
                        'kernel_sources': cand_ks, 'dataset_omitted': omitted}

            for attempt in count(1):
                suffix = '' if attempt == 1 else f'-r{attempt}'
                title_suffix = '' if attempt == 1 else f' R{attempt}'
                slug = base_slug + suffix
                title = base_title + title_suffix
                limit = f'/{max_retries}' if max_retries else ''
                if len(race_accounts) > 1:
                    if progress_cb:
                        names = ', '.join(f'{a} ({u})' for a, u in race_accounts)
                        progress_cb(f'Racing accounts {names} for {slug}, attempt {attempt}{limit}...')
                    with ThreadPoolExecutor(max_workers=len(race_accounts)) as pool:
                        futs = [pool.submit(_push_candidate, a, u, slug, title) for a, u in race_accounts]
                        pushed = [fut.result() for fut in futs]
                else:
                    cand_acc, cand_owner = race_accounts[0]
                    if progress_cb:
                        progress_cb(f'Pushing {cand_owner}/{slug} on account {cand_acc} ({cand_owner}), attempt {attempt}{limit}...')
                    pushed = [_push_candidate(cand_acc, cand_owner, slug, title)]

                if any(p['dataset_omitted'] for p in pushed):
                    use_dataset = False
                    if progress_cb:
                        progress_cb('Kaggle omitted the dataset. Downloading the model on this worker.')

                deadline = time.monotonic() + queue_wait_seconds
                winner = None
                last_statuses = {}
                try:
                    while True:
                        wait_step = 2 if len(pushed) > 1 else 3
                        time.sleep(min(wait_step, max(0, deadline - time.monotonic())))
                        with ThreadPoolExecutor(max_workers=len(pushed)) as pool:
                            results = list(pool.map(get_status, pushed))
                        for item, st in zip(pushed, results):
                            status = (st['status'] or '').split('.')[-1].upper()
                            last_statuses[item['handle']] = (status, st['raw'])
                            if status == 'RUNNING' and winner is None:
                                winner = item
                        if winner is not None:
                            break
                        terminal = [
                            (item['handle'], st['raw']) for item, st in zip(pushed, results)
                            if (st['status'] or '').split('.')[-1].upper() in ('COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED')
                        ]
                        if len(terminal) == len(pushed):
                            raise RuntimeError(f"Serving kernel {terminal[0][0]} stopped: {terminal[0][1]}")
                        if time.monotonic() >= deadline:
                            if all(s != 'QUEUED' for s, _ in last_statuses.values()):
                                h0, (_, r0) = next(iter(last_statuses.items()))
                                raise RuntimeError(f'Could not confirm {h0} is queued: {r0}')
                            break
                except KeyboardInterrupt:
                    for item in pushed:
                        if (get_status(item)['status'] or '').split('.')[-1].upper() == 'QUEUED':
                            _delete_queued(item['account'], item['handle'])
                    raise

                if winner is not None:
                    losers = [item for item in pushed if item is not winner]
                    if losers:
                        def _cleanup_losers(items):
                            for item in items:
                                try:
                                    _delete_queued(item['account'], item['handle'])
                                except Exception as exc:
                                    loser_cleanup_errors.append((item['handle'], str(exc)))
                        loser_cleanup_thread = threading.Thread(target=_cleanup_losers, args=(losers,))
                        loser_cleanup_thread.start()
                    account = winner['account']
                    owner = winner['owner']
                    running_handle = winner['handle']
                    running_slug = winner['slug']
                    kernel_sources = winner['kernel_sources']
                    job = winner
                    break

                with ThreadPoolExecutor(max_workers=len(pushed)) as pool:
                    list(pool.map(lambda it: _delete_queued(it['account'], it['handle']), pushed))
                if max_retries and attempt >= max_retries:
                    raise TimeoutError(f"{pushed[0]['handle']} remained queued after {attempt} attempts")
                if progress_cb:
                    progress_cb(f"{pushed[0]['handle']} stayed QUEUED. Deleted and retrying...")

        session = {
            'account': account,
            'owner': owner,
            'slug': running_slug,
            'attempts': attempt,
            'running_s': round(time.monotonic() - started, 3),
            'handle': running_handle,
            'preset': preset,
            'context': context,
            'model': served_model_name,
            'qsa_top_blocks': qsa_top_blocks,
            'kernel_sources': kernel_sources,
            'dataset': protocol['serve_dataset'] if use_dataset else None,
            'api_key': session_key,
            'started_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'url': None,
            'base_url': None,
            'runtime': None,
        }
        session_path = _save_session(session, root)
        if progress_cb:
            progress_cb(f'{running_handle} is RUNNING. Waiting for model load and HTTPS tunnel...')

        if not wait_ready:
            session['session_file'] = str(session_path)
            return session

        deadline = time.monotonic() + ready_timeout_seconds
        tunnel_evt = None
        runtime_mode = None
        next_status = time.monotonic() + 20
        while time.monotonic() < deadline:
            poll_start = time.monotonic()
            slice_timeout = min(20, max(5, int(deadline - time.monotonic())))
            if call_kaggle is _DEFAULT_CALL_KAGGLE:
                log_res = call_kaggle(
                    account, ['kernels', 'logs', '--follow', running_handle],
                    timeout=slice_timeout,
                    stop_when=lambda line: parse_tunnel_ready(line)[0] is not None,
                )
            else:
                log_res = call_kaggle(account, ['kernels', 'logs', '--follow', running_handle], timeout=slice_timeout)
            tunnel_evt, runtime_mode = parse_tunnel_ready(log_res.stdout + '\n' + log_res.stderr)
            if tunnel_evt:
                break
            # Some Kaggle CLI versions exit immediately when the log stream is not ready.
            time.sleep(max(0, 2 - (time.monotonic() - poll_start)))
            if time.monotonic() < next_status:
                continue
            next_status = time.monotonic() + 20
            st = get_status(job)
            if st['status'] and any(x in st['status'].upper() for x in ('COMPLETE', 'ERROR', 'CANCEL')):
                log_res = call_kaggle(account, ['kernels', 'logs', running_handle], timeout=30)
                raise RuntimeError(f"Serving kernel {running_handle} exited ({st['status']}):\n{(log_res.stdout + log_res.stderr)[-2500:]}")
        if not tunnel_evt:
            raise TimeoutError(f'Timed out after {ready_timeout_seconds}s waiting for tunnel_ready on {running_handle}')

        session['tunnel_s'] = round(time.monotonic() - started, 3)
        session['url'] = tunnel_evt['url']
        session['base_url'] = tunnel_evt['base_url']
        session['runtime'] = runtime_mode or ('sm75_fork' if kernel_sources else 'prebuilt')
        _save_session(session, root)

        if run_smoke:
            if progress_cb:
                progress_cb(f"Tunnel live at {session['base_url']}. Running remote smoke check...")
            smoke_err = None
            for _ in range(5):
                try:
                    session['smoke'] = smoke_endpoint(
                        session['url'], api_key=session_key, model=served_model_name,
                        run_vision=run_vision_smoke, launch_start=started,
                    )
                    smoke_err = None
                    break
                except Exception as exc:
                    smoke_err = str(exc)
                    time.sleep(4)
            if smoke_err:
                session['smoke_error'] = smoke_err
            _save_session(session, root)
        session['session_file'] = str(session_path)
        return session
    finally:
        if loser_cleanup_thread is not None:
            loser_cleanup_thread.join(timeout=15)
            if loser_cleanup_errors and progress_cb:
                for handle, msg in loser_cleanup_errors:
                    progress_cb(f'Warning: failed to delete queued runner-up kernel {handle}: {msg}')


def _clear_session_files(root=None):
    session_file_path(root).unlink(missing_ok=True)
    local_legacy = (Path(root) / SESSION_FILENAME) if root else Path(SESSION_FILENAME)
    if local_legacy.exists():
        local_legacy.unlink(missing_ok=True)


def _suspend_clients_safe():
    try:
        from .clients import suspend_connected_clients
        return [item['client'] for item in suspend_connected_clients()]
    except Exception:
        return []


def stop_kaggle_serve(root=None):
    path = session_file_path(root)
    if not path.exists():
        suspended = _suspend_clients_safe()
        return {
            'stopped': False,
            'note': 'No active serving session found',
            'suspended_clients': suspended,
        }
    session = read_json(path)
    res = call_kaggle(session['account'], ['kernels', 'delete', session['handle'], '--yes'], timeout=60)
    combined = (res.stdout + res.stderr).strip()
    already_gone = bool(re.search(r'\b404\b', combined)) or ('not found' in combined.lower())
    stopped = (res.returncode == 0) or already_gone
    suspended = []
    if stopped:
        _clear_session_files(root)
        suspended = _suspend_clients_safe()
    return {
        'stopped': stopped,
        'handle': session['handle'],
        'account': session['account'],
        'session_retained': not stopped,
        'output': combined[-400:],
        'suspended_clients': suspended,
    }


def _worker_is_terminal(status_str):
    if not status_str:
        return False
    upper = str(status_str).upper()
    return any(tok in upper for tok in ('COMPLETE', 'ERROR', 'CANCEL', 'NOT_FOUND', 'DELETED'))


def serve_status_info(root=None):
    session = load_session(root)
    if not session:
        suspended = _suspend_clients_safe()
        return {
            'active': False,
            'note': 'No active serving session found',
            'suspended_clients': suspended,
        }
    st = get_status(session)
    live = None
    if session.get('url'):
        try:
            live = request_json(session['url'] + '/health', timeout=10)
        except Exception as exc:
            live = {'error': str(exc)}
    worker = st.get('status')
    raw_status = (st.get('raw') or '').lower()
    kernel_gone = (
        _worker_is_terminal(worker)
        or (st.get('returncode', 0) != 0 and (bool(re.search(r'\b404\b', raw_status)) or 'not found' in raw_status))
    )
    dead_tunnel = (
        bool(session.get('url'))
        and st.get('returncode', 0) == 0
        and bool(worker)
        and 'RUNNING' not in str(worker).upper()
        and isinstance(live, dict)
        and 'error' in live
    )
    if kernel_gone or dead_tunnel:
        _clear_session_files(root)
        suspended = _suspend_clients_safe()
        return {
            'active': False,
            'expired': True,
            'handle': session['handle'],
            'account': session['account'],
            'worker_status': worker,
            'note': f"Server {session['handle']} is no longer running ({worker or 'stopped'})",
            'suspended_clients': suspended,
        }
    return {
        'active': True,
        'handle': session['handle'],
        'account': session['account'],
        'preset': session['preset'],
        'context': session['context'],
        'runtime': session.get('runtime'),
        'base_url': session.get('base_url'),
        'worker_status': worker,
        'health': live,
        'session_file': str(session_file_path(root)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=[
        'status', 'logs', 'collect', 'launch', 'quota',
        'serve', 'serve-status', 'smoke', 'bench', 'stop-serve',
    ])
    p.add_argument('--job', default='all')
    p.add_argument('--root', type=Path, default=None)
    p.add_argument('--queue-wait', type=int)
    p.add_argument('--max-retries', type=int, help=f'Serve attempts (default {DEFAULT_SERVE_MAX_RETRIES}; 0 retries indefinitely)')
    p.add_argument('--start-attempt', type=int, default=1)
    p.add_argument('--preset', choices=['quality', 'fast'], default='fast')
    p.add_argument('--account', default='auto', help='Kaggle account number or auto (highest GPU quota)')
    p.add_argument('--context', type=int, default=65536)
    p.add_argument('--served-model-name', default=DEFAULT_SERVED_MODEL_NAME)
    p.add_argument('--api-key', help='Explicit bearer/x-api-key (default: generated per session)')
    p.add_argument('--max-hours', type=float, default=8.5)
    p.add_argument('--qsa-top-blocks', type=int, help='SM75 fork QSA top blocks (e.g. 256 or 512)')
    p.add_argument('--no-dataset', action='store_true', help='Download original model files and prepare them at startup')
    p.add_argument('--no-sm75-fork', action='store_true', help='Skip mounted SM75 fork export')
    p.add_argument('--build-sm75-fork', action='store_true', help='Build SM75 fork from source inside the kernel')
    p.add_argument('--no-wait', action='store_true', help='Return as soon as the Kaggle kernel is RUNNING')
    p.add_argument('--no-smoke', action='store_true', help='Skip live remote smoke test after tunnel_ready')
    p.add_argument('--vision', action='store_true', help='Include multimodal image check in smoke test')
    p.add_argument('--ready-timeout', type=int, default=900)
    p.add_argument('--url', help='Explicit server URL for smoke/bench (defaults to active session)')
    p.add_argument('--tokens', type=int, default=256, help='Output tokens per prompt for quick bench')
    p.add_argument('--json', action='store_true', dest='as_json', help='Print raw JSON output')
    args = p.parse_args()

    if args.action == 'serve':
        session = launch_kaggle_serve(
            args.root, preset=args.preset, account=args.account, context=args.context,
            served_model_name=args.served_model_name, api_key=args.api_key,
            max_hours=args.max_hours, qsa_top_blocks=args.qsa_top_blocks,
            use_dataset=not args.no_dataset, use_sm75_fork=not args.no_sm75_fork, build_sm75_fork=args.build_sm75_fork,
            queue_wait_seconds=SERVE_QUEUE_WAIT if args.queue_wait is None else args.queue_wait,
            max_retries=DEFAULT_SERVE_MAX_RETRIES if args.max_retries is None else args.max_retries,
            wait_ready=not args.no_wait, ready_timeout_seconds=args.ready_timeout,
            run_smoke=not args.no_smoke, run_vision_smoke=args.vision,
        )
        redacted = {**session, 'api_key': f"*** (saved in {session.get('session_file')})"}
        print(json.dumps(redacted, indent=2))
        if session.get('base_url'):
            print(f"\nOPENAI_BASE_URL={session['base_url']}")
            print(f"MODEL={session['model']}")
        return

    if args.action == 'serve-status':
        print(json.dumps(serve_status_info(args.root), indent=2))
        return

    if args.action in ('smoke', 'bench'):
        url = args.url
        api_key = args.api_key or os.environ.get('KINFER_API_KEY')
        model = args.served_model_name
        if not url:
            session = load_session(args.root)
            if session:
                url = session.get('url')
                api_key = api_key or session.get('api_key')
                model = session.get('model', model)
        if not url:
            raise SystemExit('Provide --url or start a session with `kinfer serve` first')
        if args.action == 'smoke':
            print(json.dumps(smoke_endpoint(url, api_key=api_key, model=model, run_vision=args.vision), indent=2))
        else:
            report = quick_benchmark(url, api_key=api_key, model=model, max_tokens=args.tokens)
            print(json.dumps(report, indent=2) if args.as_json else format_benchmark_table(report))
        return

    if args.action == 'stop-serve':
        print(json.dumps(stop_kaggle_serve(args.root), indent=2))
        return

    if args.action == 'quota':
        for info in inspect_all_accounts():
            rem = f"{info['gpu_remaining_hours']:.2f}h" if info.get('gpu_remaining_hours') is not None else 'n/a'
            print(f"Account {info['account']} ({info.get('username') or 'error'}): GPU remaining {rem}")
        return

    jobs = read_json(config_path('jobs.json', args.root))
    selected = jobs if args.job == 'all' else {args.job: jobs[args.job]}
    for name, job in selected.items():
        handle = f"{job['owner']}/{job['slug']}"
        if args.action == 'status':
            st = get_status(job)
            print(json.dumps({'job': name, 'account': job['account'], **st}))
        elif args.action == 'launch':
            print(json.dumps(push_and_wait_running(
                args.root, name, args.queue_wait or 75, 6 if args.max_retries is None else args.max_retries, args.start_attempt
            ), indent=2))
        elif args.action == 'logs':
            res = call_kaggle(job['account'], ['kernels', 'logs', '--follow', handle], timeout=20)
            path = (args.root or Path.cwd()) / 'scratch/logs' / f'{name}.log'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(res.stdout + res.stderr, encoding='utf-8')
            print(json.dumps({'job': name, 'handle': handle, 'saved_log': str(path),
                              'tail': res.stdout[-1500:]}))
        elif args.action == 'collect':
            dest = (args.root or Path.cwd()) / 'results' / name
            dest.mkdir(parents=True, exist_ok=True)
            res = call_kaggle(job['account'], ['kernels', 'output', handle, '-p', str(dest)], timeout=600)
            print(json.dumps({'job': name, 'handle': handle, 'returncode': res.returncode,
                              'destination': str(dest), 'output': res.stdout[-1500:]}))


if __name__ == '__main__':
    main()
