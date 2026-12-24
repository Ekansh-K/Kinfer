"""Serve multimodal Qwen4-35B-A3B on Kaggle dual T4 GPUs via NInfer v3 presets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import tempfile
import subprocess
import sys
import threading
import time

from .common import (
    DEFAULT_SERVED_MODEL_NAME,
    config_path,
    default_cache_dir,
    enforce_context,
    enforce_sm75_kv,
    ensure_private_dir,
    event,
    read_json,
    redact_args,
    sha256_file,
    write_json,
    write_private_text,
)
from .engines import attach_dflash2_q8_0, build_engine, create_server, download_model_bundle, environment
from .tunnel import CloudflareTunnel


FAST_SM75_ENV = {
    'NINFER_GDN_TWO_STAGE': '1',
    'NINFER_PROMPT_FAST': '1',
    'NINFER_PROMPT_PV_F16': '1',
    'NINFER_SMALLT_PV_F16': '1',
    'NINFER_QSA_TOP_BLOCKS': '256',
    'NINFER_HC_DP4A': '1',
}

FAST_SM75_EXTRA_ARGS = [
    '--qsa-indexer-dtype', 'int8',
    '--experts-per-token', '6',
    '--expert-token-alpha',
]

PRESETS = {
    'quality': {
        'model': 'ninfer-q4km',
        'split': 'tensor',
        'tensor_split': '48,52',
        'tensor_split_by_ctx': {65536: '48,52', 131072: '44,56', 262144: '44,56'},
        'spec_type': 'dflash2',
        'draft': 7,
        'draft_min_p': 0.55,
        'lookup_ngram': 0,
        'lookup_draft_tokens': 7,
        'tp_prompt_partials': 'bf16',
        'ubatch_by_ctx': {65536: 2048, 131072: 2048, 262144: 512},
        'kv_by_ctx': {65536: 'int8', 131072: 'rk8v4', 262144: 'rk4v4'},
        'extra_args': FAST_SM75_EXTRA_ARGS,
        'env': FAST_SM75_ENV,
    },
    'fast': {
        'model': 'ninfer-iq2s',
        'split': 'tensor',
        'tensor_split': '50,50',
        'spec_type': 'dflash2',
        'draft': 7,
        'draft_min_p': 0.65,
        'lookup_ngram': 0,
        'lookup_draft_tokens': 7,
        'tp_prompt_partials': 'bf16',
        'ubatch_by_ctx': {65536: 2048, 131072: 2048, 262144: 2048},
        'kv_by_ctx': {65536: 'rk4v4', 131072: 'rk4v4', 262144: 'rk4v4'},
        'extra_args': FAST_SM75_EXTRA_ARGS,
        'env': FAST_SM75_ENV,
    },
}


def _select_by_context(table, context, fallback):
    for limit in sorted(table):
        if context <= limit:
            return table[limit]
    return table[max(table)] if table else fallback


def resolve(root, preset='quality', model_id=None, context=65536, split=None, kv=None,
            spec_type=None, draft=None, draft_min_p=None, tensor_split=None,
            ubatch=None, lookup_ngram=None, lookup_draft_tokens=None,
            tp_prompt_partials=None, qsa_top_blocks=None, prefix_reuse=True, vision=True,
            vision_residency='overlay', host='127.0.0.1', port=8080,
            served_model_name=DEFAULT_SERVED_MODEL_NAME, api_key=None, cors=False):
    enforce_context(context)
    if preset not in PRESETS:
        raise ValueError(f'Unknown preset {preset}; choose from {sorted(PRESETS)}')
    base = PRESETS[preset]
    protocol = read_json(config_path('protocol.json', root))
    models = read_json(config_path('models.json', root))
    chosen_model = model_id or base['model']
    if chosen_model not in models:
        raise ValueError(f'Unknown model {chosen_model}; choose from {sorted(models)}')
    spec = models[chosen_model]
    resolved_kv = kv or _select_by_context(base['kv_by_ctx'], context, 'int8')
    enforce_sm75_kv(resolved_kv)
    resolved_split = split or base['split']
    resolved_spec = spec_type or base['spec_type']
    resolved_draft = base['draft'] if draft is None else int(draft)
    resolved_min_p = base['draft_min_p'] if draft_min_p is None else float(draft_min_p)
    resolved_tsplit = (
        tensor_split
        if tensor_split is not None
        else (
            _select_by_context(base['tensor_split_by_ctx'], context, base['tensor_split'])
            if base.get('tensor_split_by_ctx')
            else base['tensor_split']
        )
    )
    resolved_ubatch = ubatch if ubatch is not None else _select_by_context(base['ubatch_by_ctx'], context, None)
    resolved_lookup = base['lookup_ngram'] if lookup_ngram is None else int(lookup_ngram)
    resolved_lookup_tokens = base['lookup_draft_tokens'] if lookup_draft_tokens is None else int(lookup_draft_tokens)
    resolved_partials = tp_prompt_partials or base['tp_prompt_partials']

    profile = {
        'id': f'serve-{preset}-{chosen_model}-{resolved_kv}-{resolved_spec}d{resolved_draft}',
        'preset': preset,
        'host': host,
        'port': int(port),
        'served_model_name': served_model_name,
        'split': resolved_split,
        'tensor_split': resolved_tsplit,
        'kv': resolved_kv,
        'spec_type': resolved_spec,
        'draft': resolved_draft,
        'context_tokens': context,
        'vision': vision,
        'vision_residency': vision_residency,
        'tp_prompt_partials': resolved_partials,
        'prefix_reuse': bool(prefix_reuse),
    }
    if api_key:
        profile['api_key'] = str(api_key)
    if cors:
        profile['cors'] = True
    if resolved_ubatch:
        profile['ubatch'] = resolved_ubatch
    if resolved_draft > 0:
        profile['draft_min_p'] = resolved_min_p
    if resolved_lookup > 0:
        profile['lookup_ngram'] = resolved_lookup
        profile['lookup_draft_tokens'] = resolved_lookup_tokens
    extra_args = list(base.get('extra_args') or [])
    if extra_args:
        profile['extra_args'] = extra_args
    env = dict(base.get('env') or {})
    t4_profile = config_path('t4-device-profile.json', root)
    if t4_profile.is_file() and 'NINFER_DEVICE_PROFILES' not in os.environ:
        env.setdefault('NINFER_DEVICE_PROFILES', str(t4_profile))
    if qsa_top_blocks is not None:
        env['NINFER_QSA_TOP_BLOCKS'] = str(int(qsa_top_blocks))
    if env:
        profile['env'] = env
    return spec['engine'], spec, profile, protocol


def mounted_bundle(spec, dataset, attach, inputs=Path('/kaggle/input')):
    """Resolve only the requested dataset under legacy and owner-qualified Kaggle mounts."""
    owner, slug = dataset.split('/')[:2]
    root = inputs / 'datasets' / owner / slug
    if not root.is_dir():
        root = inputs / slug
    if not root.is_dir():
        return None
    model = spec['attached_model'] if attach else spec['model']
    bundle = {'mmproj': None}
    for role, pin in [('model', model), ('engram', spec['engram'])]:
        path = root / pin['file']
        if not path.is_file() or path.stat().st_size != pin['size']:
            raise RuntimeError(f'Missing or truncated dataset asset {path}. Retry with --no-dataset.')
        bundle[role] = path
    event('dataset_mounted', dataset=dataset, model=model['file'])
    return bundle


def _buffer_mounted_model(profile, model, directory):
    """Reuse the verifier's page cache for NInfer's otherwise direct model reads."""
    source = Path(__file__).with_name('engines') / 'mounted_model.c'
    library = Path(directory) / 'mounted_model.so'
    try:
        subprocess.run(['cc', '-O2', '-fopenmp', '-shared', '-fPIC', '-o', str(library), str(source)],
                       check=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        event('model_buffering_unavailable')
        return False
    env = profile.setdefault('env', {})
    preload = env.get('LD_PRELOAD', os.environ.get('LD_PRELOAD', ''))
    env['LD_PRELOAD'] = f'{library} {preload}'.strip()
    env['KINFER_MOUNTED_MODEL'] = str(model)
    return True


def _mounted_sha256(path, workers, chunk=8 << 20):
    """SHA-256 of ordered binary chunk digests. Only digests wait for earlier reads."""
    def read(offset):
        with path.open('rb', buffering=0) as handle:
            handle.seek(offset)
            return hashlib.sha256(handle.read(chunk)).digest()

    root = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=workers) as readers:
        for digest in readers.map(read, range(0, path.stat().st_size, chunk)):
            root.update(digest)
    return root.hexdigest()


def _verify_bundle(bundle, model, engram, roots, marker=None, cancel=None):
    # Follow NInfer's load order to avoid evicting model pages with Engram.
    for role, pin in (('model', model), ('engram', engram)):
        if role == 'engram' and marker is not None:
            deadline = time.monotonic() + 180
            while not marker.exists() and time.monotonic() < deadline:
                if cancel.wait(0.1):
                    raise InterruptedError('Cancelled during dataset verification')
        path = bundle[role]
        root = roots.get(pin['sha256'])
        digest = _mounted_sha256(path, 80) if root else sha256_file(path)
        if digest != (root or pin['sha256']):
            raise RuntimeError(f"SHA-256 mismatch for {pin['file']}")
        event('weight_verified', file=pin['file'])


def _prefetch_bundle(bundle, marker=None, cancel=None, workers=80, chunk=8 << 20):
    """Zero-hash parallel page-cache warmer for immutable version-pinned Kaggle datasets."""
    def warm(path):
        if not isinstance(path, Path) or not path.is_file():
            return
        size = path.stat().st_size
        if size <= 0:
            return

        def touch(offset):
            if cancel is not None and cancel.is_set():
                return
            try:
                # Open a separate handle per chunk: Kaggle's gcsfuse serializes concurrent
                # preads on a shared fd and tears down HTTP range streams on offset jumps.
                with path.open('rb', buffering=0) as handle:
                    handle.seek(offset)
                    handle.read(chunk)
            except OSError:
                pass

        readers = ThreadPoolExecutor(max_workers=workers)
        try:
            for _ in readers.map(touch, range(0, size, chunk)):
                if cancel is not None and cancel.is_set():
                    break
        finally:
            readers.shutdown(wait=False, cancel_futures=True)

    warm(bundle['model'])
    if cancel is not None and cancel.is_set():
        return
    if marker is not None:
        deadline = time.monotonic() + 180
        while not marker.exists() and time.monotonic() < deadline:
            if cancel is not None and cancel.wait(0.05):
                return
    if cancel is not None and cancel.is_set():
        return
    warm(bundle['engram'])


def main(*, kaggle=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preset', choices=sorted(PRESETS), default='quality',
                   help='quality (UD-Q4_K_M + DFlash2 d7, +4.6%% higher quality than fast, 114-123 tps) or fast (GSQ-RCO-IQ2_S + DFlash2 d7, ~11%% faster than quality, 126-138 tps)')
    p.add_argument('--model', help='Override model key from configs/models.json')
    p.add_argument('--root', type=Path, default=None, help='Optional repo root override for configs')
    p.add_argument('--context', type=int, default=65536)
    p.add_argument('--split', choices=['layer', 'tensor'])
    p.add_argument('--tensor-split', help='Device ratio, e.g. 44,56 or auto')
    p.add_argument('--kv', help='KV cache dtype (fp16, int8, k8v4, rk8v4, rk4v4, rk4v4-e8)')
    p.add_argument('--spec', choices=['none', 'mtp', 'dflash2'])
    p.add_argument('--draft', type=int)
    p.add_argument('--draft-min-p', type=float)
    p.add_argument('--ubatch', type=int)
    p.add_argument('--lookup-ngram', type=int, help='0 disables context lookup; e.g. 8 for copy/edit tasks')
    p.add_argument('--lookup-draft-tokens', type=int, help='Draft length for context lookup (default 7)')
    p.add_argument('--tp-prompt-partials', choices=['bf16', 'fp32'], help='TP prompt partial dtype (default bf16)')
    p.add_argument('--qsa-top-blocks', type=int, help='SM75 fork QSA top blocks (64..512, default 512; 256 boosts 64K-256K speed)')
    p.add_argument('--no-prefix-reuse', action='store_true', help='Disable KV prefix reuse across turns')
    p.add_argument('--vision-residency', choices=['overlay', 'resident', 'cpu'], default='overlay')
    p.add_argument('--no-vision', action='store_true')
    p.add_argument('--host', default='127.0.0.1', help='Bind host (default 127.0.0.1)')
    p.add_argument('--port', type=int, default=8080, help='Bind port (default 8080; 0 picks a free port)')
    p.add_argument('--served-model-name', default=DEFAULT_SERVED_MODEL_NAME,
                   help=f'OpenAI API model name (default {DEFAULT_SERVED_MODEL_NAME})')
    p.add_argument('--api-key', default=None, help='Bearer/x-api-key required for /v1/* requests (or KINFER_API_KEY env)')
    p.add_argument('--cors', action='store_true', help='Send permissive CORS headers (opt-in for browser UIs)')
    p.add_argument('--tunnel', action='store_true', help='Expose the server via Cloudflare Quick Tunnel')
    p.add_argument('--max-hours', type=float, default=0.0, help='Optional graceful shutdown timer in hours (e.g. 8.5 on Kaggle)')
    p.add_argument('--build-sm75-fork', action='store_true', help='Build our patched SM75 NInfer v3 fork from source if not prebuilt')
    p.add_argument('--scratch', type=Path, default=None)
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--binary', type=Path)
    p.add_argument('--dataset', action='store_true', help='Use the mounted Kaggle serving dataset')
    p.add_argument('--verify-mounted', action='store_true', help='Run full SHA-256 verification on mounted Kaggle dataset files')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    if args.scratch is None:
        args.scratch = Path('/tmp/kinfer-serve') if kaggle else ensure_private_dir(default_cache_dir() / 'serve')
    if args.output is None:
        args.output = Path('/kaggle/working/kinfer-serve-out') if kaggle else ensure_private_dir(default_cache_dir() / 'serve-out')

    tunnel_enabled = bool(args.tunnel)
    non_loopback = str(args.host).strip().lower() not in ('127.0.0.1', 'localhost', '::1')

    env_api_key = os.environ.pop('KINFER_API_KEY', None)
    api_key = args.api_key or env_api_key
    generated_key = False
    if (tunnel_enabled or non_loopback) and not api_key and not args.dry_run:
        api_key = f'sk-kinfer-{secrets.token_urlsafe(24)}'
        generated_key = True
    cors = bool(args.cors)

    engine, spec, profile, protocol = resolve(
        args.root, preset=args.preset, model_id=args.model, context=args.context,
        split=args.split, kv=args.kv, spec_type=args.spec, draft=args.draft,
        draft_min_p=args.draft_min_p, tensor_split=args.tensor_split, ubatch=args.ubatch,
        lookup_ngram=args.lookup_ngram, lookup_draft_tokens=args.lookup_draft_tokens,
        tp_prompt_partials=args.tp_prompt_partials, qsa_top_blocks=args.qsa_top_blocks,
        prefix_reuse=not args.no_prefix_reuse,
        vision=not args.no_vision, vision_residency=args.vision_residency,
        host=args.host, port=args.port, served_model_name=args.served_model_name,
        api_key=api_key, cors=cors,
    )
    binary = args.binary.resolve() if args.binary else (
        args.scratch.resolve() / 'runtime-ninfer-prebuilt/extracted/ninfer-serve'
    )
    needs_dflash2_attach = bool(
        profile.get('spec_type') == 'dflash2' and not spec.get('dflash2_bundled') and spec.get('dflash2_source')
    )
    if args.dry_run:
        base_model = args.scratch / 'models' / spec['model']['file']
        model_path = (
            args.scratch / 'models-dflash2' / f'{base_model.stem}-dflash2-q8_0.ninfer'
            if needs_dflash2_attach else base_model
        )
        dummy_bundle = {
            'model': model_path,
            'engram': args.scratch / 'models' / spec['engram']['file'],
            'mmproj': None,
        }
        if args.dataset:
            owner, slug = protocol['serve_dataset'].split('/')[:2]
            mount = Path('/kaggle/input/datasets') / owner / slug
            model = spec['attached_model'] if needs_dflash2_attach else spec['model']
            dummy_bundle['model'] = mount / model['file']
            dummy_bundle['engram'] = mount / spec['engram']['file']
            if not args.binary and not args.build_sm75_fork:
                binary = args.scratch.resolve() / 'runtime-ninfer/build/apps/ninfer-serve'
        server = create_server(engine, binary, dummy_bundle, profile, protocol, args.output)
        safe_profile = {k: ('***' if k == 'api_key' and v else v) for k, v in profile.items()}
        print(json.dumps({
            'engine': engine, 'preset': args.preset, 'model': args.model or PRESETS[args.preset]['model'],
            'attach_dflash2_q8_0': needs_dflash2_attach and not args.dataset, 'tunnel': tunnel_enabled,
            'build_sm75_fork': bool(args.build_sm75_fork),
            'profile': safe_profile, 'command': redact_args(server.args),
            'endpoint': server.base + '/v1/chat/completions',
        }, indent=2))
        return

    with ExitStack() as stack:
        bundle = mounted_bundle(spec, protocol['serve_dataset'], needs_dflash2_attach) if args.dataset else None
        mounted = bundle is not None
        tunnel = None
        connection = None
        pool = None
        if tunnel_enabled or mounted or kaggle:
            pool = ThreadPoolExecutor(max_workers=4)
            if tunnel_enabled:
                tunnel = CloudflareTunnel(f'http://127.0.0.1:{args.port}', args.scratch, args.output)
                stack.callback(tunnel.close)
            stack.enter_context(pool)
        if tunnel and kaggle and args.port and args.host == '127.0.0.1':
            connection = pool.submit(tunnel.connect)
        if not kaggle:
            environment(args.output, require_dual_t4=True)

        # Overlap runtime unpack and mounted_model.so compilation with tunnel connection.
        build_fut = None
        if not args.binary:
            if pool is not None:
                build_fut = pool.submit(
                    build_engine, engine, protocol, args.scratch, args.output,
                    build_sm75_fork=bool(args.build_sm75_fork), root=args.root,
                )
            else:
                binary = build_engine(
                    engine, protocol, args.scratch, args.output,
                    build_sm75_fork=bool(args.build_sm75_fork), root=args.root,
                )
        cache = None
        buf_fut = None
        if mounted and kaggle and not args.binary:
            cache = stack.enter_context(tempfile.TemporaryDirectory(prefix='kinfer-io-'))
            buf_fut = pool.submit(_buffer_mounted_model, profile, bundle['model'], cache)
        if build_fut is not None:
            binary = build_fut.result()
        if not mounted:
            if args.dataset and not kaggle:
                raise RuntimeError('Serving dataset is not mounted')
            if kaggle:
                # Kaggle can accept a push but omit an unavailable dataset source.
                event('serve_download_fallback', missing_dataset=args.dataset)
                packages = [f"huggingface_hub=={protocol['packages']['huggingface_hub']}"]
                if needs_dflash2_attach:
                    packages += ['safetensors>=0.4,<1', 'gguf>=0.10,<1']
                subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                                *packages], check=True)
            bundle = download_model_bundle(spec, args.scratch, args.output)
        if needs_dflash2_attach and not mounted:
            attached = attach_dflash2_q8_0(
                bundle['model'], spec['dflash2_source'],
                protocol['runtime_pins']['ninfer'], args.scratch, args.output,
            )
            bundle = {**bundle, 'model': attached}

        safe_profile = {k: ('***' if k == 'api_key' and v else v) for k, v in profile.items()}
        write_json(args.output / 'serving-manifest.json', {
            'engine': engine, 'preset': args.preset, 'profile': safe_profile,
            'tunnel': tunnel_enabled, 'auth_required': bool(api_key),
        })
        stopped = threading.Event()
        prev = {s: signal.signal(s, lambda *_: stopped.set()) for s in (signal.SIGINT, signal.SIGTERM)}
        deadline = (time.monotonic() + args.max_hours * 3600.0) if args.max_hours > 0 else None
        try:
            marker = None
            prefetch_stop = threading.Event()
            if buf_fut is not None:
                if buf_fut.result():
                    marker = Path(cache) / 'engram.start'
                    env = profile['env']
                    env['KINFER_MOUNTED_ENGRAM'] = str(bundle['engram'])
                    env['KINFER_ENGRAM_START'] = str(marker)
                    env.setdefault('CUDA_MODULE_LOADING', 'LAZY')
                    env.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
                else:
                    # Without the reader, NInfer opens the remote table in random
                    # mode. Keep the previous local Engram path in that case.
                    import shutil
                    table = Path(cache) / bundle['engram'].name
                    shutil.copyfile(bundle['engram'], table)
                    bundle['engram'] = table
            check = None
            if mounted:
                model = spec['attached_model'] if needs_dflash2_attach else spec['model']
                if args.verify_mounted or not kaggle:
                    check = pool.submit(_verify_bundle, bundle, model, spec['engram'],
                                        protocol.get('chunk_sha256_8mib', {}), marker, stopped)
                    stack.callback(stopped.set)
                else:
                    # Version-pinned Kaggle dataset: mounted_bundle already verified exact sizes;
                    # warm page cache without burning vCPUs on 37 GiB SHA-256 or blocking readiness.
                    pool.submit(_prefetch_bundle, bundle, marker, prefetch_stop)
                    stack.callback(prefetch_stop.set)
            server = create_server(engine, binary, bundle, profile, protocol, args.output)
            if tunnel and connection is None:
                def start_tunnel(base):
                    nonlocal connection
                    tunnel.target_url = base
                    connection = pool.submit(tunnel.connect)

                server.on_started = start_tunnel
            stack.enter_context(server)
            prefetch_stop.set()
            if check is not None:
                check.result()
            event('serving_ready', engine=engine, preset=args.preset,
                  model=profile['served_model_name'], context=args.context,
                  vision=not args.no_vision, auth_required=bool(api_key),
                  endpoint=server.base + '/v1/chat/completions')
            if generated_key:
                key_notice = {'note': 'Session API key generated; pass --api-key or KINFER_API_KEY to supply your own.'}
                if not kaggle:
                    key_file = write_private_text(args.output / 'api-key.txt', api_key + '\n')
                    key_notice['key_file'] = str(key_file)
                event('generated_api_key_notice', **key_notice)
            if tunnel:
                connection.result()
                tunnel.verify()
            while not stopped.wait(2):
                if server.process.poll() is not None:
                    raise RuntimeError('Inference server exited; inspect server log')
                if tunnel is not None:
                    tunnel.ensure_alive()
                if deadline is not None and time.monotonic() >= deadline:
                    event('max_hours_reached', max_hours=args.max_hours)
                    break
        finally:
            for s, handler in prev.items():
                signal.signal(s, handler)
            if not kaggle:
                try:
                    from .clients import suspend_connected_clients
                    suspend_connected_clients()
                except Exception:
                    pass


if __name__ == '__main__':
    main()
