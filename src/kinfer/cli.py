"""Interactive and subcommand CLI for Kinfer on Kaggle dual T4 GPUs."""
import argparse
import json
import os
import sys

from . import __version__, ui
from .banner import render_intro_banner
from .bench import format_benchmark_table, quick_benchmark
from .clients import (
    CLIENTS,
    attach_client,
    detach_client,
    detect_clients,
    load_connected,
    sync_connected_clients,
)
from .common import DEFAULT_SERVED_MODEL_NAME
from .control import (
    launch_kaggle_serve,
    load_session,
    serve_status_info,
    smoke_endpoint,
    stop_kaggle_serve,
)
from .kaggle_auth import (
    accounts_file_path,
    add_account,
    find_kaggle_cli,
    inspect_all_accounts,
    install_kaggle_cli,
    load_accounts,
    remove_account,
)

# Best verified dual-T4 numbers (see README benchmark table).
PRESETS = {
    'fast': {
        'model': 'IQ2_S',
        'summary': 'IQ2_S · 168.2 code / 199.6 prose t/s · 81.25% quality · ~9.6 GiB/GPU',
        'qsa_top_blocks': 256,
        'context': {
            65536: '182.4 t/s median · 57.6s TTFT on a full 64K prompt',
            131072: '113.2 t/s · 129.9s TTFT on a full 128K prompt',
            262144: '122.1 t/s · 268.9s TTFT on a full 256K prompt',
        },
    },
    'quality': {
        'model': 'UD-Q4_K_M',
        'summary': 'UD-Q4_K_M · 130.1 code / 196.7 prose t/s · 85.0% quality · ~14 GiB/GPU',
        'qsa_top_blocks': 512,
        'context': {
            65536: '147.5 t/s median · 57.4s TTFT on a full 64K prompt',
            131072: '86.6 t/s · 121.4s TTFT on a full 128K prompt',
            262144: '77.5 t/s · 324.6s TTFT on a full 256K prompt',
        },
    },
}


def ensure_cli_guided(auto_yes=False):
    cli = find_kaggle_cli()
    if cli:
        return cli
    ui.warn('Kaggle CLI was not found on PATH.')
    if not auto_yes and sys.stdin.isatty():
        if not ui.confirm('Install the Kaggle CLI now (uv or pip)?'):
            raise SystemExit('Install it with `uv tool install kaggle` or `pip install kaggle`, then rerun `kinfer`.')
    ui.step('Installing Kaggle CLI...')
    cli = install_kaggle_cli()
    ui.success(f'Kaggle CLI ready at {cli}')
    return cli


def _guided_add_account(slot=None):
    print()
    ui.step('Create a token at https://www.kaggle.com/settings -> API -> Create New Token')
    ui.step('Paste a KGAT_... token (recommended) or legacy username:key')
    token = ui.prompt('Kaggle API token (hidden)', secret=True)
    if not token:
        ui.warn('No token entered; skipped.')
        return None
    ui.step('Verifying token with Kaggle...')
    info = add_account(token, slot=slot)
    ui.success(f"Saved account {info['account']} ({info['username']}) to {info['saved_to']} (chmod 600)")
    return info


def run_setup(auto_yes=False, show_banner=True):
    if show_banner:
        ui.clear()
        render_intro_banner()
    ensure_cli_guided(auto_yes=auto_yes)
    accounts = load_accounts()
    if accounts:
        ui.success(f"{len(accounts)} Kaggle account(s) configured (slots {', '.join(sorted(accounts, key=int))})")
        if not sys.stdin.isatty() or not ui.confirm('Add another Kaggle account?', default_yes=False):
            _print_quotas()
            return
    else:
        ui.warn('No Kaggle API tokens configured yet.')
    while True:
        try:
            _guided_add_account()
        except Exception as exc:
            ui.error(str(exc))
        if not sys.stdin.isatty() or not ui.confirm('Add another Kaggle account?', default_yes=False):
            break
    _print_quotas()


def _quota_rows(infos):
    rows = []
    for item in infos:
        hours = item.get('gpu_remaining_hours')
        status = ('ok', ui.OK) if item.get('ok') else ((item.get('error') or 'auth failed')[:36], ui.ERR)
        rows.append([item['account'], item.get('username') or '-',
                     f'{hours:.2f}h' if hours is not None else 'n/a', status])
    return rows


def _print_quotas(infos=None):
    if infos is None:
        ui.step('Checking Kaggle GPU quotas...')
        infos = inspect_all_accounts()
    if not infos:
        ui.warn('No Kaggle accounts configured. Run `kinfer setup` to add one.')
        return infos
    print()
    print(ui.table(['Slot', 'Username', 'GPU left', 'Status'], _quota_rows(infos), align=['<', '<', '>', '<']))
    return infos


def _print_serve_summary(session):
    rows = [
        ('Status', 'live' if session.get('base_url') else 'starting', ui.OK if session.get('base_url') else ui.WARN),
        ('Preset', f"{session['preset']} · {int(session['context']) // 1024}K context · {session.get('runtime') or 'runtime pending'}"),
        ('Account', f"{session.get('account', '-')} ({session.get('owner', '-')})"),
        ('Kernel', session['handle']),
    ]
    if session.get('base_url'):
        rows += [
            ('Base URL', session['base_url'], ui.ACCENT),
            ('Model', session['model']),
            ('API key', f"saved in {session.get('session_file')}"),
        ]
    sm = session.get('smoke')
    if sm:
        ok = sm.get('health', {}).get('status') == 'ok' and sm.get('auth_enforced') and sm.get('stream_ok')
        rows.append(('Smoke', f"health {sm.get('health', {}).get('status')} · auth {sm.get('auth_enforced')} · "
                              f"stream {sm.get('stream_ok')} · TTFT {sm.get('ttft_s')}s", ui.OK if ok else ui.WARN))
    elif session.get('smoke_error'):
        rows.append(('Smoke', session['smoke_error'], ui.WARN))
    print()
    print(ui.panel('Kinfer server', rows))


def _print_status(info):
    if not info.get('active'):
        print(ui.panel('Server', [('Status', 'no active server', ui.DIM)]))
        return
    health = info.get('health') or {}
    state = 'live' if health.get('status') == 'ok' else (health.get('error') or 'starting')
    print(ui.panel('Server', [
        ('Status', state, ui.OK if state == 'live' else ui.WARN),
        ('Base URL', info.get('base_url') or 'tunnel starting', ui.ACCENT),
        ('Preset', f"{info['preset']} · {int(info['context']) // 1024}K context · {info.get('runtime') or 'runtime pending'}"),
        ('Kernel', f"{info['handle']} (account {info['account']})"),
        ('Worker', str(info.get('worker_status', '')).replace('KernelWorkerStatus.', '')),
        ('Session', info.get('session_file', '')),
    ]))


def _print_stop(res):
    if res.get('stopped'):
        ui.success(f"Stopped and deleted {res['handle']} (account {res['account']})")
    else:
        ui.warn(res.get('note') or res.get('output') or 'Stop failed')


def _resolve_target(args):
    url = getattr(args, 'url', None)
    api_key = getattr(args, 'api_key', None) or os.environ.get('KINFER_API_KEY')
    model = getattr(args, 'served_model_name', DEFAULT_SERVED_MODEL_NAME)
    if not url:
        session = load_session()
        if session:
            url = session.get('url')
            api_key = api_key or session.get('api_key')
            model = session.get('model', model)
    return url, api_key, model


def _home_panel():
    accounts = load_accounts()
    session = load_session()
    rows = [('Accounts', f"{len(accounts)} configured ({', '.join(sorted(accounts, key=int)) or 'none'})")]
    if session and session.get('base_url'):
        rows += [('Server', session['base_url'], ui.OK),
                 ('Preset', f"{session['preset']} · {int(session['context']) // 1024}K · account {session['account']}")]
    elif session:
        rows.append(('Server', f"starting · {session['handle']}", ui.WARN))
    else:
        rows.append(('Server', 'none', ui.DIM))
    connected = load_connected().get('clients') or []
    if connected:
        rows.append(('Clients', ', '.join(connected) + ' (auto-sync)', ui.ACCENT))
    print()
    print(ui.panel('Kinfer', rows))


def _start_server_flow():
    names = list(PRESETS)
    p_idx = ui.select('Preset', [(n, PRESETS[n]['summary']) for n in names])
    if p_idx is None:
        return False
    preset = names[p_idx]
    ctx_opts = list(PRESETS[preset]['context'])
    c_idx = ui.select('Context', [(f'{c // 1024}K', PRESETS[preset]['context'][c]) for c in ctx_opts])
    if c_idx is None:
        return False

    ui.step('Checking Kaggle GPU quotas...')
    infos = inspect_all_accounts()
    usable = [i for i in infos if i.get('ok')]
    best = max(usable, key=lambda i: i.get('gpu_remaining_hours') or 0, default=None)
    acc_items = [('auto', f"highest GPU quota · {best['username']} ({best['gpu_remaining_hours']:.1f}h left)"
                  if best else 'highest GPU quota')]
    acc_items += [
        (f"account {i['account']}",
         f"{i.get('username') or '-'} · {i['gpu_remaining_hours']:.1f}h left" if i.get('ok')
         else f"{i.get('username') or '-'} · {(i.get('error') or 'auth failed')[:40]}")
        for i in infos
    ]
    a_idx = ui.select('Kaggle account', acc_items)
    if a_idx is None:
        return False
    account = 'auto' if a_idx == 0 else infos[a_idx - 1]['account']

    session = launch_kaggle_serve(
        preset=preset, account=account, context=ctx_opts[c_idx],
        qsa_top_blocks=PRESETS[preset]['qsa_top_blocks'],
        run_smoke=True, run_vision_smoke=False, progress_cb=ui.step,
    )
    _print_serve_summary(session)
    if session.get('base_url'):
        synced = sync_connected_clients(session)
        for item in synced:
            ui.success(f"Synced {CLIENTS[item['client']]['label']} -> {item['usage']}")
    return True


def _bench_flow():
    session = load_session()
    if not session or not session.get('url'):
        ui.warn('No active server. Start one first, or run `kinfer bench --url <url>`.')
        return True
    url, key, model = session['url'], session.get('api_key'), session.get('model', DEFAULT_SERVED_MODEL_NAME)
    ui.step(f'Running Code + Prose benchmark against {url}...')
    report = quick_benchmark(url, api_key=key, model=model, max_tokens=256)
    print()
    print(format_benchmark_table(report))
    return True


def _accounts_flow():
    idx = ui.select('Kaggle accounts', [
        ('Check quotas', 'Live GPU hours left on every account'),
        ('Add account', 'Paste a new Kaggle API token'),
        ('Remove account', 'Delete a saved token'),
    ])
    if idx is None:
        return False
    if idx == 0:
        _print_quotas()
    elif idx == 1:
        _guided_add_account()
    elif idx == 2:
        accounts = load_accounts()
        slots = sorted(accounts, key=int)
        if not slots:
            ui.warn('No accounts configured.')
            return True
        s_idx = ui.select('Remove which account?', [(f'account {s}', accounts[s].get('source') or '') for s in slots])
        if s_idx is None or not ui.confirm(f'Remove account {slots[s_idx]}?', default_yes=False):
            return False
        remove_account(slots[s_idx])
        ui.success(f'Removed account {slots[s_idx]}')
    return True


def _stop_flow():
    session = load_session()
    if not session:
        ui.warn('No active server to stop.')
        return True
    if not ui.confirm(f"Stop and delete {session['handle']}?"):
        return False
    ui.step('Deleting Kaggle kernel...')
    _print_stop(stop_kaggle_serve())
    return True


def custom_client_details(session):
    """Build connection fields and copy-ready Bash / PowerShell env snippets for custom clients."""
    base_url = (session.get('base_url') or (session.get('url', '').rstrip('/') + '/v1')).rstrip('/')
    api_key = session.get('api_key') or ''
    model = session.get('model') or DEFAULT_SERVED_MODEL_NAME
    bash = (
        f'export OPENAI_BASE_URL="{base_url}"\n'
        f'export OPENAI_API_KEY="{api_key}"\n'
        f'export OPENAI_MODEL="{model}"'
    )
    powershell = (
        f'$env:OPENAI_BASE_URL="{base_url}"\n'
        f'$env:OPENAI_API_KEY="{api_key}"\n'
        f'$env:OPENAI_MODEL="{model}"'
    )
    return {
        'base_url': base_url,
        'api_key': api_key,
        'model': model,
        'bash': bash,
        'powershell': powershell,
    }


def _print_custom_client_view(details, copied_msg=None):
    rows = [
        ('Base URL', details['base_url'], ui.ACCENT),
        ('API key', details['api_key'] or '(none)', ui.ICE),
        ('Model', details['model'], ui.OK),
    ]
    print()
    print(ui.panel('Custom client (OpenAI-compatible)', rows))
    print(f"\n  {ui.paint('Bash / zsh:', ui.STEEL, True)}")
    for line in details['bash'].splitlines():
        print(f"    {ui.paint(line, ui.ICE)}")
    print(f"\n  {ui.paint('PowerShell:', ui.STEEL, True)}")
    for line in details['powershell'].splitlines():
        print(f"    {ui.paint(line, ui.ICE)}")
    print()
    if copied_msg:
        ui.success(copied_msg)


def _custom_client_flow(session, inside_alt=False):
    details = custom_client_details(session)
    if not ui.interactive():
        _print_custom_client_view(details)
        return True

    copy_items = [
        ('Copy Base URL', details['base_url'], 'Base URL'),
        ('Copy API key', details['api_key'], 'API key'),
        ('Copy Model name', details['model'], 'Model name'),
        ('Copy Bash export snippet', details['bash'], 'Bash export snippet'),
        ('Copy PowerShell $env: snippet', details['powershell'], 'PowerShell $env: snippet'),
        ('Back', None, None),
    ]
    copied_msg = None
    while True:
        if inside_alt:
            ui.clear()
            render_intro_banner(animate=False)
        _print_custom_client_view(details, copied_msg=copied_msg)
        idx = ui.select(
            'Copy to clipboard (one by one)',
            [(label, (val.splitlines()[0][:52] if val else '')) for label, val, _ in copy_items],
            hint='↑/↓ move · enter copy · esc back',
        )
        if idx is None or copy_items[idx][1] is None:
            return False
        _, payload, name = copy_items[idx]
        ok, method = ui.copy_clipboard(payload)
        if ok:
            copied_msg = f'Copied {name} to clipboard ({method})'
        else:
            copied_msg = None
            ui.warn(f'Clipboard unavailable ({method}); copy {name} from the panel above.')


def _connect_flow(inside_alt=False):
    session = load_session()
    detected = detect_clients()
    items = []
    for c in detected:
        tags = []
        if c['connected']:
            tags.append('connected')
        elif c['installed']:
            tags.append('detected')
        tag_str = f"[{' · '.join(tags)}] " if tags else ''
        items.append((c['label'], f"{tag_str}{c['desc']}"))
    items.append(('Custom client', 'Show Base URL, API key, model name, env snippets & copy to clipboard'))
    items.append(('Disconnect a client', 'Remove Kinfer config from a connected CLI'))

    idx = ui.select('Connect coding client', items)
    if idx is None:
        return False

    if idx == len(detected) + 1:
        connected = [c for c in detected if c['connected']]
        if not connected:
            ui.warn('No clients are currently connected.')
            return True
        d_idx = ui.select('Disconnect which client?', [(c['label'], c['config_path']) for c in connected])
        if d_idx is None:
            return False
        res = detach_client(connected[d_idx]['id'])
        ui.success(f"Disconnected {connected[d_idx]['label']} ({res['config']})")
        return True

    if not session or not session.get('base_url'):
        ui.warn('No active server with a live tunnel URL. Start a server first.')
        return True

    if idx == len(detected):
        return _custom_client_flow(session, inside_alt=inside_alt)

    cid = detected[idx]['id']
    res = attach_client(cid, session)
    ui.success(f"{CLIENTS[cid]['label']} connected -> {res['usage']}")
    ui.step(f"Config: {res['config']}")
    return True


MENU = [
    ('Start server', 'Launch a private Qwen4-35B server on Kaggle dual T4 GPUs', _start_server_flow),
    ('Connect client', 'Connect to a pre-existing or custom client', lambda: _connect_flow(inside_alt=True)),
    ('Benchmark', 'Live Code + Prose TPS on the active server', _bench_flow),
    ('Status', 'Server health and Kaggle GPU quotas', lambda: (_print_status(serve_status_info()), _print_quotas())),
    ('Accounts', 'Check quotas, add, or remove Kaggle accounts', _accounts_flow),
    ('Stop server', 'Delete the active Kaggle kernel', _stop_flow),
    ('Exit', '', None),
]


def _interactive_menu():
    # Use the alternate screen buffer from the very start (including first-time setup)
    # so prior uv/pip install output is cleared and never clips the logo.
    ui.alt_screen(True)
    first = True
    try:
        ensure_cli_guided()
        if not load_accounts():
            ui.clear()
            render_intro_banner(animate=True)
            first = False
            ui.warn('First-time setup: add at least one Kaggle API token to launch dual-T4 servers.')
            try:
                run_setup(show_banner=False)
            except (KeyboardInterrupt, ui.Cancelled):
                return
            if not load_accounts():
                return

        while True:
            ui.clear()
            render_intro_banner(animate=first)
            first = False
            _home_panel()
            try:
                idx = ui.select('What do you want to do?', [(label, desc) for label, desc, _ in MENU],
                                hint='↑/↓ move · enter select · esc quit')
            except KeyboardInterrupt:
                idx = None
            if idx is None or MENU[idx][2] is None:
                break
            try:
                keep = MENU[idx][2]()
            except (KeyboardInterrupt, ui.Cancelled):
                keep = False
            except Exception as exc:
                ui.error(str(exc))
                keep = True
            if keep:
                ui.pause()
    finally:
        ui.alt_screen(False)
    session = load_session()
    if session and session.get('base_url'):
        _print_serve_summary(session)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        if sys.stdin.isatty():
            _interactive_menu()
            return
        argv = ['--help']

    if argv[0] == 'local':
        from . import serve as local_serve
        sys.argv = ['kinfer-serve', *argv[1:]]
        local_serve.main()
        return

    p = argparse.ArgumentParser(
        prog='kinfer',
        description='Kinfer CLI: launch, benchmark, and manage Qwen4-35B-A3B dual-T4 servers on Kaggle.',
    )
    p.add_argument('--version', action='version', version=f'kinfer {__version__}')
    sub = p.add_subparsers(dest='cmd')

    p_setup = sub.add_parser('setup', help='Check/install Kaggle CLI and configure one or more Kaggle API tokens')
    p_setup.add_argument('-y', '--yes', action='store_true', help='Auto-install Kaggle CLI without prompting')

    p_acc = sub.add_parser('accounts', help='Manage configured Kaggle accounts and check live GPU quotas')
    p_acc.add_argument('action', nargs='?', choices=['list', 'add', 'remove', 'quota'], default='quota')
    p_acc.add_argument('--slot', type=int, help='Account slot number for add/remove')
    p_acc.add_argument('--token', help='Kaggle API token (prefer interactive prompt or KAGGLE_API_TOKEN env)')

    p_serve = sub.add_parser('serve', help='Launch a private Kaggle dual-T4 OpenAI API server with HTTPS tunnel')
    p_serve.add_argument('--preset', choices=['fast', 'quality'], default='fast')
    p_serve.add_argument('--account', default='auto', help='Kaggle account number or auto (highest GPU quota)')
    p_serve.add_argument('--context', type=int, default=65536)
    p_serve.add_argument('--served-model-name', default=DEFAULT_SERVED_MODEL_NAME)
    p_serve.add_argument('--api-key', help='Custom bearer/x-api-key (default: generated per session)')
    p_serve.add_argument('--max-hours', type=float, default=8.5)
    p_serve.add_argument('--qsa-top-blocks', type=int, help='SM75 fork QSA top blocks (e.g. 256 or 512)')
    p_serve.add_argument('--no-sm75-fork', action='store_true')
    p_serve.add_argument('--build-sm75-fork', action='store_true')
    p_serve.add_argument('--no-wait', action='store_true')
    p_serve.add_argument('--no-smoke', action='store_true')
    p_serve.add_argument('--vision', action='store_true', help='Include multimodal vision check in startup smoke')
    p_serve.add_argument('--ready-timeout', type=int, default=900)
    p_serve.add_argument('--queue-wait', type=int, default=75)
    p_serve.add_argument('--max-retries', type=int, default=8)
    p_serve.add_argument('--json', action='store_true', dest='as_json')

    p_status = sub.add_parser('status', help='Check active serving session and Kaggle GPU quotas')
    p_status.add_argument('--quotas', action='store_true', help='Also fetch live GPU quotas for all accounts')
    p_status.add_argument('--json', action='store_true', dest='as_json')

    p_bench = sub.add_parser('bench', help='Quick benchmark showing current Code TPS and Prose TPS')
    p_bench.add_argument('--url', help='Server URL (defaults to active session)')
    p_bench.add_argument('--api-key', help='API key (defaults to active session)')
    p_bench.add_argument('--served-model-name', default=DEFAULT_SERVED_MODEL_NAME)
    p_bench.add_argument('--tokens', type=int, default=256, help='Max output tokens per workload (default 256)')
    p_bench.add_argument('--json', action='store_true', dest='as_json')

    p_smoke = sub.add_parser('smoke', help='Verify /health, auth enforcement, /v1/models, streaming, and vision')
    p_smoke.add_argument('--url', help='Server URL (defaults to active session)')
    p_smoke.add_argument('--api-key', help='API key (defaults to active session)')
    p_smoke.add_argument('--served-model-name', default=DEFAULT_SERVED_MODEL_NAME)
    p_smoke.add_argument('--vision', action='store_true')

    sub.add_parser('stop', help='Stop and delete the active Kaggle serving kernel')

    p_conn = sub.add_parser('connect', help='Attach active server to OpenCode, Codex CLI, Pi, Claude Code, or custom client')
    p_conn.add_argument('client', nargs='?', choices=[*CLIENTS.keys(), 'custom'], default=None)

    p_disc = sub.add_parser('disconnect', help='Remove Kinfer config from OpenCode, Codex CLI, Pi, or Claude Code')
    p_disc.add_argument('client', choices=[*CLIENTS.keys(), 'all'])

    p_banner = sub.add_parser('banner', help='Show the Kinfer metallic shine CLI logo intro')
    p_banner.add_argument('--no-anim', action='store_true', help='Render static logo without shine sweep')
    p_banner.add_argument('--compact', action='store_true', help='Use compact emblem height')

    args = p.parse_args(argv)
    if args.cmd == 'setup':
        run_setup(auto_yes=args.yes)
    elif args.cmd == 'accounts':
        ensure_cli_guided()
        if args.action == 'list':
            accounts = load_accounts()
            print(json.dumps({
                'file': str(accounts_file_path()),
                'accounts': [{'account': k, 'variable': accounts[k]['variable'], 'source': accounts[k].get('source')}
                             for k in sorted(accounts, key=int)],
            }, indent=2))
        elif args.action == 'add':
            if args.token:
                info = add_account(args.token, slot=args.slot)
                print(json.dumps(info, indent=2))
            else:
                _guided_add_account(slot=args.slot)
        elif args.action == 'remove':
            if args.slot is None:
                raise SystemExit('Specify --slot <number> to remove')
            removed = remove_account(args.slot)
            ui.success(f'Removed Kaggle account {removed}')
        else:
            _print_quotas()
    elif args.cmd == 'serve':
        session = launch_kaggle_serve(
            preset=args.preset, account=args.account, context=args.context,
            served_model_name=args.served_model_name, api_key=args.api_key,
            max_hours=args.max_hours, qsa_top_blocks=args.qsa_top_blocks,
            use_sm75_fork=not args.no_sm75_fork, build_sm75_fork=args.build_sm75_fork,
            queue_wait_seconds=args.queue_wait, max_retries=args.max_retries,
            wait_ready=not args.no_wait, ready_timeout_seconds=args.ready_timeout,
            run_smoke=not args.no_smoke, run_vision_smoke=args.vision,
            progress_cb=(None if args.as_json else ui.step),
        )
        if args.as_json:
            if session.get('base_url'):
                sync_connected_clients(session)
            print(json.dumps({**session, 'api_key': f"*** ({session.get('session_file')})"}, indent=2))
        else:
            _print_serve_summary(session)
            if session.get('base_url'):
                for item in sync_connected_clients(session):
                    ui.success(f"Synced {CLIENTS[item['client']]['label']} -> {item['usage']}")
    elif args.cmd == 'status':
        info = serve_status_info()
        if args.as_json:
            print(json.dumps(info, indent=2))
        else:
            _print_status(info)
        if args.quotas:
            _print_quotas()
    elif args.cmd == 'bench':
        url, api_key, model = _resolve_target(args)
        if not url:
            raise SystemExit('No active session found. Start a server with `kinfer serve` or pass --url.')
        report = quick_benchmark(url, api_key=api_key, model=model, max_tokens=args.tokens)
        print(json.dumps(report, indent=2) if args.as_json else format_benchmark_table(report))
    elif args.cmd == 'smoke':
        url, api_key, model = _resolve_target(args)
        if not url:
            raise SystemExit('No active session found. Start a server with `kinfer serve` or pass --url.')
        print(json.dumps(smoke_endpoint(url, api_key=api_key, model=model, run_vision=args.vision), indent=2))
    elif args.cmd == 'stop':
        _print_stop(stop_kaggle_serve())
    elif args.cmd == 'connect':
        if args.client is None:
            _connect_flow(inside_alt=False)
        else:
            session = load_session()
            if not session or not session.get('base_url'):
                raise SystemExit('No active server with a live tunnel URL. Start a server with `kinfer serve` first.')
            if args.client == 'custom':
                _custom_client_flow(session, inside_alt=False)
            else:
                res = attach_client(args.client, session)
                ui.success(f"{CLIENTS[args.client]['label']} connected -> {res['usage']} ({res['config']})")
    elif args.cmd == 'disconnect':
        targets = list(CLIENTS) if args.client == 'all' else [args.client]
        for cid in targets:
            res = detach_client(cid)
            ui.success(f"Disconnected {CLIENTS[cid]['label']} ({res['config']})")
    elif args.cmd == 'banner':
        render_intro_banner(animate=not args.no_anim, compact=(True if args.compact else None))
    else:
        p.print_help()


if __name__ == '__main__':
    main()
