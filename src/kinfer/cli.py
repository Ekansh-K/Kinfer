"""Interactive and subcommand CLI for Kinfer on Kaggle dual T4 GPUs."""
import argparse
import getpass
import json
import os
from pathlib import Path
import sys

from . import __version__
from .banner import render_intro_banner
from .bench import format_benchmark_table, quick_benchmark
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


def _prompt(text, default=None):
    suffix = f' [{default}]' if default is not None else ''
    raw = input(f'{text}{suffix}: ').strip()
    return raw if raw else (str(default) if default is not None else '')


def _confirm(text, default_yes=True):
    hint = 'Y/n' if default_yes else 'y/N'
    raw = input(f'{text} [{hint}]: ').strip().lower()
    if not raw:
        return default_yes
    return raw in ('y', 'yes')


def ensure_cli_guided(auto_yes=False):
    cli = find_kaggle_cli()
    if cli:
        return cli
    print('Kaggle CLI was not found on PATH.')
    if not auto_yes and sys.stdin.isatty():
        if not _confirm('Install the Kaggle CLI automatically now (using uv or pip)?', default_yes=True):
            raise SystemExit('Install Kaggle CLI with `uv tool install kaggle` or `pip install kaggle`, then rerun `kinfer`.')
    print('Installing Kaggle CLI...')
    cli = install_kaggle_cli()
    print(f'Kaggle CLI ready at {cli}')
    return cli


def _guided_add_account(slot=None):
    print('\nGet a Kaggle API token from: https://www.kaggle.com/settings -> API -> Create New Token')
    print('Paste a KGAT_... token (recommended) or legacy username:key.')
    token = getpass.getpass('Kaggle API token (input hidden): ').strip()
    if not token:
        print('No token entered; skipping.')
        return None
    print('Verifying token with Kaggle...')
    info = add_account(token, slot=slot)
    print(f"Saved Account {info['account']} ({info['username']}) to {info['saved_to']} (chmod 600).")
    return info


def run_setup(auto_yes=False, show_banner=True):
    if show_banner:
        render_intro_banner()
    ensure_cli_guided(auto_yes=auto_yes)
    accounts = load_accounts()
    if accounts:
        print(f"Found {len(accounts)} configured Kaggle account(s) (slots: {', '.join(sorted(accounts, key=int))}).")
        if not sys.stdin.isatty() or not _confirm('Add another Kaggle account?', default_yes=False):
            _print_quotas()
            return
    else:
        print('No Kaggle API tokens configured yet.')
    while True:
        try:
            _guided_add_account()
        except Exception as exc:
            print(f'Error: {exc}')
        if not sys.stdin.isatty() or not _confirm('Add another Kaggle account?', default_yes=False):
            break
    _print_quotas()


def _print_quotas():
    infos = inspect_all_accounts()
    if not infos:
        print('No Kaggle accounts configured. Run `kinfer setup` to add one.')
        return infos
    print(f"\n{'Slot':<6} {'Username':<20} {'GPU Remaining':>14}  {'Status'}")
    print('-' * 54)
    for item in infos:
        rem = f"{item['gpu_remaining_hours']:.2f}h" if item.get('gpu_remaining_hours') is not None else 'n/a'
        status = 'ok' if item.get('ok') else (item.get('error') or 'auth failed')[:40]
        print(f"{item['account']:<6} {(item.get('username') or '-'):<20} {rem:>14}  {status}")
    return infos


def _print_serve_summary(session):
    print('\nKinfer server is live:')
    print(f"  Preset:   {session['preset']} (context {session['context']}, runtime {session.get('runtime')})")
    print(f"  Account:  {session['account']} ({session['owner']}) -> {session['handle']}")
    if session.get('base_url'):
        print(f"  Base URL: {session['base_url']}")
        print(f"  Model:    {session['model']}")
        print(f"  API Key:  saved in {session.get('session_file')} (chmod 600)")
    if session.get('smoke'):
        sm = session['smoke']
        print(f"  Smoke:    health={sm.get('health', {}).get('status')} auth={sm.get('auth_enforced')} "
              f"stream={sm.get('stream_ok')} ttft={sm.get('ttft_s')}s")
        if sm.get('vision'):
            print(f"  Vision:   passed={sm['vision'].get('passed')} ({sm['vision'].get('elapsed_s')}s)")
    elif session.get('smoke_error'):
        print(f"  Smoke warning: {session['smoke_error']}")


def _resolve_target(args):
    url = getattr(args, 'url', None)
    api_key = getattr(args, 'api_key', None) or os.environ.get('KINFER_API_KEY')
    model = getattr(args, 'served_model_name', 'kinfer')
    if not url:
        session = load_session()
        if session:
            url = session.get('url')
            api_key = api_key or session.get('api_key')
            model = session.get('model', model)
    return url, api_key, model


def _interactive_menu():
    render_intro_banner()
    ensure_cli_guided()
    if not load_accounts():
        print('\nFirst-time setup: add at least one Kaggle API token to launch dual-T4 servers.')
        run_setup(show_banner=False)
        if not load_accounts():
            return

    while True:
        accounts = load_accounts()
        session = load_session()
        print('\n' + '=' * 56)
        print(f"Accounts configured: {len(accounts)} ({', '.join(sorted(accounts, key=int))})")
        if session and session.get('base_url'):
            print(f"Active server: {session['base_url']} ({session['preset']}, account {session['account']})")
        elif session:
            print(f"Active kernel: {session['handle']} (account {session['account']}, starting)")
        else:
            print('Active server: none')
        print('=' * 56)
        print('1. Start server - fast preset (IQ2_S + SM75 fork, ~180 TPS)')
        print('2. Start server - quality preset (UD-Q4_K_M + SM75 fork, 85% quality)')
        print('3. Quick benchmark (Code TPS + Prose TPS)')
        print('4. Smoke test (Health + Auth + Streaming + Vision)')
        print('5. Check server status & Kaggle GPU quotas')
        print('6. Manage Kaggle accounts (add / remove / list)')
        print('7. Stop active Kaggle server')
        print('0. Exit')

        choice = input('\nSelect option: ').strip()
        try:
            if choice in ('0', 'q', 'quit', 'exit'):
                return
            elif choice in ('1', '2'):
                preset = 'fast' if choice == '1' else 'quality'
                ctx = int(_prompt('Context tokens (65536, 131072, 262144)', '65536'))
                acc = _prompt('Kaggle account number or auto (picks highest GPU quota)', 'auto')
                qsa = _prompt('QSA top blocks (512 exact, 256 faster)', '256' if preset == 'fast' else '512')
                qsa_val = int(qsa) if qsa else None
                session = launch_kaggle_serve(
                    preset=preset, account=acc, context=ctx, qsa_top_blocks=qsa_val,
                    run_smoke=True, run_vision_smoke=False,
                    progress_cb=lambda msg: print(f'  -> {msg}', flush=True),
                )
                _print_serve_summary(session)
            elif choice == '3':
                session = load_session()
                if not session or not session.get('url'):
                    url = _prompt('Server URL (no active session found)')
                    if not url:
                        continue
                    key = getpass.getpass('API key (leave blank if none): ').strip() or None
                    model = _prompt('Model ID', 'kinfer')
                else:
                    url, key, model = session['url'], session.get('api_key'), session.get('model', 'kinfer')
                print(f'Running quick Code + Prose benchmark against {url}...')
                report = quick_benchmark(url, api_key=key, model=model, max_tokens=256)
                print('\n' + format_benchmark_table(report))
            elif choice == '4':
                session = load_session()
                if not session or not session.get('url'):
                    print('No active session with a tunnel URL. Start a server first or run `kinfer smoke --url ...`.')
                    continue
                res = smoke_endpoint(session['url'], api_key=session.get('api_key'),
                                     model=session.get('model', 'kinfer'), run_vision=True)
                print(json.dumps(res, indent=2))
            elif choice == '5':
                print('\nServer status:')
                print(json.dumps(serve_status_info(), indent=2))
                _print_quotas()
            elif choice == '6':
                _print_quotas()
                act = _prompt('Action (add / remove / back)', 'add').lower()
                if act == 'add':
                    _guided_add_account()
                elif act == 'remove':
                    slot = _prompt('Account slot number to remove')
                    if slot:
                        remove_account(slot)
                        print(f'Removed account {slot}.')
            elif choice == '7':
                res = stop_kaggle_serve()
                print(json.dumps(res, indent=2))
            else:
                print('Invalid selection.')
        except KeyboardInterrupt:
            print('\nCancelled.')
        except Exception as exc:
            print(f'Error: {exc}')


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
    p_serve.add_argument('--served-model-name', default='kinfer')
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

    p_bench = sub.add_parser('bench', help='Quick benchmark showing current Code TPS and Prose TPS')
    p_bench.add_argument('--url', help='Server URL (defaults to active session)')
    p_bench.add_argument('--api-key', help='API key (defaults to active session)')
    p_bench.add_argument('--served-model-name', default='kinfer')
    p_bench.add_argument('--tokens', type=int, default=256, help='Max output tokens per workload (default 256)')
    p_bench.add_argument('--json', action='store_true', dest='as_json')

    p_smoke = sub.add_parser('smoke', help='Verify /health, auth enforcement, /v1/models, streaming, and vision')
    p_smoke.add_argument('--url', help='Server URL (defaults to active session)')
    p_smoke.add_argument('--api-key', help='API key (defaults to active session)')
    p_smoke.add_argument('--served-model-name', default='kinfer')
    p_smoke.add_argument('--vision', action='store_true')

    sub.add_parser('stop', help='Stop and delete the active Kaggle serving kernel')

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
            print(f'Removed Kaggle account {removed}.')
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
            progress_cb=(None if args.as_json else lambda msg: print(f'-> {msg}', flush=True)),
        )
        if args.as_json:
            print(json.dumps({**session, 'api_key': f"*** ({session.get('session_file')})"}, indent=2))
        else:
            _print_serve_summary(session)
    elif args.cmd == 'status':
        print(json.dumps(serve_status_info(), indent=2))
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
        print(json.dumps(stop_kaggle_serve(), indent=2))
    elif args.cmd == 'banner':
        render_intro_banner(animate=not args.no_anim, compact=(True if args.compact else None))
    else:
        p.print_help()


if __name__ == '__main__':
    main()
