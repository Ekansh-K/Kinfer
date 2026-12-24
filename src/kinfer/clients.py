"""Auto-attach and detach Kinfer's active server in popular coding CLIs (OpenCode, Codex CLI, Pi, Claude Code)."""
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import subprocess
import time

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 compatibility
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None

from .common import DEFAULT_SERVED_MODEL_NAME
from .kaggle_auth import accounts_file_path

CODEX_START = '# >>> kinfer >>>'
CODEX_END = '# <<< kinfer <<<'

CLIENTS = {
    'opencode': {
        'label': 'OpenCode',
        'desc': 'Adds kinfer/<model> to ~/.config/opencode/opencode.json (CLI + App /models)',
        'bin': 'opencode',
    },
    'codex': {
        'label': 'Codex CLI',
        'desc': 'Adds kinfer to ~/.codex/config.toml (codex /model + Codex App)',
        'bin': 'codex',
    },
    'pi': {
        'label': 'Pi',
        'desc': 'Adds kinfer to ~/.pi/agent/models.json (/model)',
        'bin': 'pi',
    },
    'claude': {
        'label': 'Claude Code',
        'desc': 'Points ~/.claude/settings.json at Kinfer (CLI + Claude Desktop Code)',
        'bin': 'claude',
    },
}


def _is_windows():
    return os.name == 'nt'


def _chmod_private(path):
    if _is_windows():
        return
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _atomic_write_text(path, text, private=True, preserve_mode=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_mode = None
    if preserve_mode and not _is_windows() and path.is_file():
        try:
            existing_mode = stat.S_IMODE(path.stat().st_mode)
        except OSError:
            existing_mode = None
    target_mode = 0o600 if private else (existing_mode if existing_mode is not None else 0o644)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp')
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, 'O_NOFOLLOW'):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, 0o600 if private else target_mode)
    try:
        if not _is_windows() and hasattr(os, 'fchmod'):
            try:
                os.fchmod(fd, target_mode)
            except OSError:
                pass
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as fh:
            fd = -1
            fh.write(text)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if not _is_windows() or attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _connected_state_path():
    return accounts_file_path().parent / 'connected.json'


def load_connected():
    path = _connected_state_path()
    if not path.is_file():
        return {'clients': [], 'active': False, 'claude_backup': None, 'codex_backup': None}
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        clients = [c for c in (data.get('clients') or []) if c in CLIENTS]
        active = bool(data['active']) if 'active' in data else bool(clients)
        return {
            'clients': clients,
            'active': active,
            'claude_backup': data.get('claude_backup'),
            'codex_backup': data.get('codex_backup'),
        }
    except Exception:
        return {'clients': [], 'active': False, 'claude_backup': None, 'codex_backup': None}


def _save_connected(state):
    path = _connected_state_path()
    payload = {
        'clients': list(state.get('clients') or []),
        'active': bool(state.get('active', False)),
        'claude_backup': state.get('claude_backup'),
        'codex_backup': state.get('codex_backup'),
    }
    _atomic_write_text(path, json.dumps(payload, indent=2) + '\n', private=True)


def _opencode_path():
    override = os.environ.get('OPENCODE_CONFIG')
    if override:
        return Path(override).expanduser()
    if os.environ.get('XDG_CONFIG_HOME'):
        return Path(os.environ['XDG_CONFIG_HOME']).expanduser() / 'opencode' / 'opencode.json'
    return Path.home() / '.config' / 'opencode' / 'opencode.json'


def _codex_dir():
    override = os.environ.get('CODEX_HOME')
    if override:
        return Path(override).expanduser()
    return Path.home() / '.codex'


def _codex_path():
    return _codex_dir() / 'config.toml'


def _codex_profile_path():
    return _codex_dir() / 'kinfer.config.toml'


def _codex_catalog_path():
    return _codex_dir() / 'kinfer-models.json'


def _pi_path():
    override = os.environ.get('PI_CODING_AGENT_DIR')
    if override:
        return Path(override).expanduser() / 'models.json'
    return Path.home() / '.pi' / 'agent' / 'models.json'


def _claude_path():
    override = os.environ.get('CLAUDE_CONFIG_DIR')
    if override:
        return Path(override).expanduser() / 'settings.json'
    return Path.home() / '.claude' / 'settings.json'


def client_config_path(name):
    return {
        'opencode': _opencode_path,
        'codex': _codex_path,
        'pi': _pi_path,
        'claude': _claude_path,
    }[name]()


def _find_client_bin(bin_name):
    found = shutil.which(bin_name)
    if found:
        return found
    home = Path.home()
    dirs = [home / '.local' / 'bin', home / '.opencode' / 'bin', home / '.bun' / 'bin']
    exts = ('',)
    if _is_windows():
        appdata = os.environ.get('APPDATA')
        if appdata:
            dirs.append(Path(appdata) / 'npm')
        local_appdata = os.environ.get('LOCALAPPDATA')
        if local_appdata:
            local_root = Path(local_appdata)
            dirs.extend([
                local_root / 'Programs' / bin_name,
                local_root / 'Programs' / bin_name.capitalize(),
                local_root / 'AnthropicClaude',
            ])
        exts = ('.exe', '.cmd', '.bat', '.ps1', '')
    for directory in dirs:
        for ext in exts:
            cand = directory / f'{bin_name}{ext}'
            if cand.is_file():
                return str(cand)
    return None


def detect_clients():
    """Return status dicts for all supported clients (installed and whether Kinfer is connected)."""
    state = load_connected()
    connected = set(state['clients'])
    is_active = bool(state.get('active'))
    out = []
    for cid, meta in CLIENTS.items():
        cfg = client_config_path(cid)
        installed = bool(_find_client_bin(meta['bin']) or cfg.parent.exists())
        out.append({
            'id': cid,
            'label': meta['label'],
            'desc': meta['desc'],
            'installed': installed,
            'connected': cid in connected,
            'active': cid in connected and is_active,
            'config_path': str(cfg),
        })
    return out


def _read_json_obj(path):
    if not path.is_file():
        return {}
    raw = path.read_text(encoding='utf-8-sig').strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f'{path} does not contain a JSON object')
    return data


def _write_json_obj(path, data):
    _atomic_write_text(path, json.dumps(data, indent=2) + '\n', private=True)


def _session_fields(session):
    base_url = (session.get('base_url') or '').rstrip('/')
    root_url = (session.get('url') or base_url.removesuffix('/v1')).rstrip('/')
    if not base_url and root_url:
        base_url = root_url + '/v1'
    if not base_url:
        raise RuntimeError('Active session has no live tunnel URL yet.')
    api_key = session.get('api_key') or ''
    model = session.get('model') or DEFAULT_SERVED_MODEL_NAME
    ctx = int(session.get('context') or 65536)
    preset = session.get('preset') or 'fast'
    return root_url, base_url, api_key, model, ctx, preset


def _reload_opencode():
    """Ask a running OpenCode background service to reload config immediately (CLI + App)."""
    oc_dir = _opencode_path().parent
    if not (oc_dir / 'service.json').exists():
        return
    oc_bin = _find_client_bin('opencode')
    if not oc_bin:
        return
    try:
        subprocess.run([oc_bin, 'reload'], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3)
    except Exception:
        pass


def _attach_opencode(session):
    _, base_url, api_key, model, ctx, preset = _session_fields(session)
    path = _opencode_path()
    data = _read_json_obj(path)
    data.setdefault('$schema', 'https://opencode.ai/config.json')
    providers = data.setdefault('provider', {})
    providers['kinfer'] = {
        'npm': '@ai-sdk/openai-compatible',
        'name': 'Kinfer (Kaggle Dual-T4)',
        'options': {
            'baseURL': base_url,
            'apiKey': api_key,
        },
        'models': {
            model: {
                'name': f'Qwen4-35B-A3B ({preset})',
                'limit': {'context': ctx, 'output': 16384},
                'modalities': {'input': ['text', 'image'], 'output': ['text']},
            },
        },
    }
    _write_json_obj(path, data)
    _reload_opencode()
    return {'client': 'opencode', 'config': str(path), 'usage': f'OpenCode -> /models -> kinfer/{model}'}


def _detach_opencode():
    path = _opencode_path()
    if not path.is_file():
        return {'client': 'opencode', 'detached': True, 'config': str(path)}
    data = _read_json_obj(path)
    providers = data.get('provider')
    if isinstance(providers, dict):
        providers.pop('kinfer', None)
    if isinstance(data.get('model'), str) and data['model'].startswith('kinfer/'):
        data.pop('model', None)
    _write_json_obj(path, data)
    _reload_opencode()
    return {'client': 'opencode', 'detached': True, 'config': str(path)}


_CODEX_TOP_KEYS = ('model', 'model_provider', 'model_context_window', 'model_catalog_json')
_TOML_TABLE_RE = re.compile(
    r'^\s*\[\[?[A-Za-z0-9_."\'-]+(?:\s*\.\s*(?:[A-Za-z0-9_-]+|"[^"]*"|\'[^\']*\'))*\]?\]\s*(?:#.*)?$'
)
_CODEX_KINFER_TABLE_RE = re.compile(
    r'^\s*\[(?:model_providers|profiles)\.(?:kinfer|"kinfer"|\'kinfer\')\]\s*(?:#.*)?$'
)
_CODEX_TOP_ASSIGN_RE = re.compile(
    r'^\s*(?:' + '|'.join(_CODEX_TOP_KEYS) + r')\s*='
)


def _format_toml_value(val):
    if isinstance(val, bool):
        return 'true' if val else 'false'
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    return json.dumps(str(val))


def _strip_codex_block(text):
    normalized = text.replace('\r\n', '\n')
    pattern = re.compile(
        r'\n*' + re.escape(CODEX_START) + r'.*?' + re.escape(CODEX_END) + r'\n*',
        re.DOTALL,
    )
    cleaned = pattern.sub('\n', normalized)
    lines = cleaned.splitlines()
    out = []
    skipping_kinfer_table = False
    for line in lines:
        if _TOML_TABLE_RE.match(line):
            skipping_kinfer_table = bool(_CODEX_KINFER_TABLE_RE.match(line))
        if not skipping_kinfer_table:
            out.append(line)
    return '\n'.join(out).strip('\n')


def _split_toml_preamble_and_tables(text):
    lines = text.splitlines() if text else []
    for idx, line in enumerate(lines):
        if _TOML_TABLE_RE.match(line):
            return lines[:idx], lines[idx:]
    return lines, []


def _parse_codex_top_scalars(cleaned):
    if tomllib is not None:
        return tomllib.loads(cleaned) if cleaned.strip() else {}
    preamble, _ = _split_toml_preamble_and_tables(cleaned)
    out = {}
    for line in preamble:
        stripped = line.strip()
        if not stripped or stripped.startswith('#') or '=' not in stripped:
            continue
        key, raw_val = stripped.split('=', 1)
        key = key.strip()
        if key not in _CODEX_TOP_KEYS:
            continue
        raw_val = raw_val.strip()
        if raw_val.startswith('"'):
            end = raw_val.rfind('"')
            if end > 0:
                try:
                    out[key] = json.loads(raw_val[:end + 1])
                except Exception:
                    out[key] = raw_val[1:end]
        elif raw_val.startswith("'") and "'" in raw_val[1:]:
            end = raw_val.find("'", 1)
            out[key] = raw_val[1:end]
        else:
            val_tok = raw_val.split('#', 1)[0].strip().replace('_', '')
            if re.fullmatch(r'[+-]?\d+', val_tok):
                out[key] = int(val_tok)
    return out


def _validate_toml(text):
    if tomllib is not None:
        tomllib.loads(text)


def _codex_kinfer_model_entry(model, ctx, preset):
    return {
        'slug': model,
        'display_name': f'{model} (Kinfer {preset})',
        'description': f'Qwen4-35B-A3B on Kaggle Dual-T4 via Kinfer ({ctx // 1024}K context, text + vision).',
        'default_reasoning_level': 'medium',
        'supported_reasoning_levels': [
            {'effort': 'low', 'description': 'Fast responses with lighter reasoning'},
            {'effort': 'medium', 'description': 'Balanced speed and reasoning'},
            {'effort': 'high', 'description': 'Full reasoning depth'},
        ],
        'shell_type': 'shell_command',
        'visibility': 'list',
        'supported_in_api': True,
        'priority': 0,
        'additional_speed_tiers': [],
        'service_tiers': [],
        'availability_nux': None,
        'upgrade': None,
        'base_instructions': (
            'You are Codex, a coding agent. Inspect files carefully, run targeted commands, '
            'and make concise, accurate edits.'
        ),
        'model_messages': None,
        'supports_reasoning_summaries': False,
        'default_reasoning_summary': 'none',
        'support_verbosity': False,
        'default_verbosity': None,
        'apply_patch_tool_type': None,
        'web_search_tool_type': 'text',
        'truncation_policy': {'mode': 'tokens', 'limit': 10000},
        'supports_parallel_tool_calls': True,
        'supports_image_detail_original': False,
        'context_window': ctx,
        'max_context_window': ctx,
        'effective_context_window_percent': 95,
        'experimental_supported_tools': [],
        'input_modalities': ['text', 'image'],
        'supports_search_tool': False,
        'supports_experimental_context': False,
        'use_responses_lite': False,
        'supports_reasoning_effort_updates': False,
        'node_repl_auto_review_required': False,
        'node_repl_disabled': True,
        'tool_mode': None,
        'multi_agent_version': None,
        'multi_agent_reasoning_effort': None,
    }


def _write_codex_model_catalog(model, ctx, preset):
    cdir = _codex_dir()
    existing = []
    for cache_name in ('models_cache.json', 'models_cache.codex_work_desktop.json'):
        cache_file = cdir / cache_name
        if not cache_file.is_file():
            continue
        try:
            cached = json.loads(cache_file.read_text(encoding='utf-8-sig'))
            items = cached.get('models') if isinstance(cached, dict) else None
            if isinstance(items, list) and items:
                existing = [m for m in items if isinstance(m, dict) and m.get('slug') != model]
                break
        except Exception:
            continue
    catalog_path = _codex_catalog_path()
    payload = {'models': [_codex_kinfer_model_entry(model, ctx, preset), *existing]}
    _write_json_obj(catalog_path, payload)
    return catalog_path


def _reload_codex_daemon():
    """Restart a running managed Codex app-server daemon so Codex App reloads config/models."""
    cdir = _codex_dir()
    if not ((cdir / 'app-server-control').exists() or (cdir / 'ipc').exists()):
        return
    codex_bin = _find_client_bin('codex')
    if not codex_bin:
        return
    env = os.environ.copy()
    env['CODEX_HOME'] = str(cdir)
    try:
        ver = subprocess.run(
            [codex_bin, 'app-server', 'daemon', 'version'],
            env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3,
        )
        running = False
        if ver.returncode == 0 and (ver.stdout or '').strip():
            try:
                parsed_ver = json.loads(ver.stdout)
                if isinstance(parsed_ver, dict):
                    running = (
                        parsed_ver.get('status') == 'running'
                        or parsed_ver.get('running') is True
                    )
            except ValueError:
                running = '"status":"running"' in (ver.stdout or '').replace(' ', '')
        if running:
            subprocess.run(
                [codex_bin, 'app-server', 'daemon', 'restart'],
                env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=5,
            )
    except Exception:
        pass


def _attach_codex(session, state):
    _, base_url, api_key, model, ctx, preset = _session_fields(session)
    catalog_path = _write_codex_model_catalog(model, ctx, preset)
    cfg_path = _codex_path()
    raw = cfg_path.read_text(encoding='utf-8-sig') if cfg_path.is_file() else ''
    cleaned = _strip_codex_block(raw)
    parsed = _parse_codex_top_scalars(cleaned)

    if state.get('codex_backup') is None:
        backup = {}
        for key in _CODEX_TOP_KEYS:
            if key not in parsed:
                continue
            val = parsed[key]
            if key == 'model_provider' and val == 'kinfer':
                continue
            if key == 'model_catalog_json' and isinstance(val, str) and Path(val).name == 'kinfer-models.json':
                continue
            if key == 'model' and val == model and parsed.get('model_provider') == 'kinfer':
                continue
            if key == 'model_context_window' and parsed.get('model_provider') == 'kinfer':
                continue
            backup[key] = val
        state['codex_backup'] = backup

    preamble, tables = _split_toml_preamble_and_tables(cleaned)
    kept_preamble = [ln for ln in preamble if not _CODEX_TOP_ASSIGN_RE.match(ln)]
    while kept_preamble and not kept_preamble[0].strip():
        kept_preamble.pop(0)
    while kept_preamble and not kept_preamble[-1].strip():
        kept_preamble.pop()

    top_updates = [
        f'model = {_format_toml_value(model)}',
        'model_provider = "kinfer"',
        f'model_context_window = {_format_toml_value(ctx)}',
        f'model_catalog_json = {_format_toml_value(str(catalog_path))}',
    ]
    provider_block = [
        CODEX_START,
        '[model_providers.kinfer]',
        'name = "Kinfer (Kaggle Dual-T4)"',
        f'base_url = {_format_toml_value(base_url)}',
        'wire_api = "responses"',
        f'experimental_bearer_token = {_format_toml_value(api_key)}',
        CODEX_END,
    ]

    sections = ['\n'.join(top_updates)]
    if kept_preamble:
        sections.append('\n'.join(kept_preamble))
    if tables:
        sections.append('\n'.join(tables).strip('\n'))
    sections.append('\n'.join(provider_block))
    final_toml = '\n\n'.join(sections) + '\n'
    _validate_toml(final_toml)
    _atomic_write_text(cfg_path, final_toml, private=True)

    # Also write kinfer.config.toml so `codex -p kinfer` continues working.
    profile_text = '\n'.join([
        CODEX_START,
        *top_updates,
        '',
        *provider_block[1:-1],
        CODEX_END,
        '',
    ])
    _atomic_write_text(_codex_profile_path(), profile_text, private=True)
    _reload_codex_daemon()
    return {
        'client': 'codex',
        'config': str(cfg_path),
        'usage': f'codex -> /model -> {model} (also active in Codex App)',
    }


def _detach_codex(state):
    cfg_path = _codex_path()
    backup = state.get('codex_backup') or {}
    if cfg_path.is_file():
        raw = cfg_path.read_text(encoding='utf-8-sig')
        cleaned = _strip_codex_block(raw)
        preamble, tables = _split_toml_preamble_and_tables(cleaned)
        kept_preamble = [ln for ln in preamble if not _CODEX_TOP_ASSIGN_RE.match(ln)]
        while kept_preamble and not kept_preamble[0].strip():
            kept_preamble.pop(0)
        while kept_preamble and not kept_preamble[-1].strip():
            kept_preamble.pop()

        restored_top = [
            f'{key} = {_format_toml_value(backup[key])}'
            for key in _CODEX_TOP_KEYS
            if key in backup
        ]
        sections = []
        if restored_top:
            sections.append('\n'.join(restored_top))
        if kept_preamble:
            sections.append('\n'.join(kept_preamble))
        if tables:
            sections.append('\n'.join(tables).strip('\n'))
        if sections:
            final_toml = '\n\n'.join(sections) + '\n'
            _validate_toml(final_toml)
            _atomic_write_text(cfg_path, final_toml, private=True)
        else:
            cfg_path.unlink()

    for extra in (_codex_profile_path(), _codex_catalog_path()):
        if extra.is_file():
            extra.unlink()
    state['codex_backup'] = None
    _reload_codex_daemon()
    return {'client': 'codex', 'detached': True, 'config': str(cfg_path)}


def _attach_pi(session):
    _, base_url, api_key, model, ctx, preset = _session_fields(session)
    path = _pi_path()
    data = _read_json_obj(path)
    data.setdefault('$schema', 'https://pi.dev/schemas/models.schema.json')
    providers = data.setdefault('providers', {})
    providers['kinfer'] = {
        'name': 'Kinfer (Kaggle Dual-T4)',
        'baseUrl': base_url,
        'api': 'openai-completions',
        'apiKey': api_key,
        'authHeader': True,
        'models': [
            {
                'id': model,
                'name': f'Qwen4-35B-A3B ({preset})',
                'contextWindow': ctx,
                'maxTokens': 16384,
                'reasoning': True,
                'input': ['text', 'image'],
            },
        ],
    }
    _write_json_obj(path, data)
    return {'client': 'pi', 'config': str(path), 'usage': f'pi -> /model -> kinfer/{model}'}


def _detach_pi():
    path = _pi_path()
    if not path.is_file():
        return {'client': 'pi', 'detached': True, 'config': str(path)}
    data = _read_json_obj(path)
    providers = data.get('providers')
    if isinstance(providers, dict):
        providers.pop('kinfer', None)
    _write_json_obj(path, data)
    return {'client': 'pi', 'detached': True, 'config': str(path)}


_CLAUDE_ENV_KEYS = (
    'ANTHROPIC_BASE_URL',
    'ANTHROPIC_AUTH_TOKEN',
    'ANTHROPIC_API_KEY',
    'ANTHROPIC_MODEL',
    'ANTHROPIC_DEFAULT_OPUS_MODEL',
    'ANTHROPIC_DEFAULT_OPUS_MODEL_NAME',
    'ANTHROPIC_DEFAULT_OPUS_MODEL_DESCRIPTION',
    'ANTHROPIC_DEFAULT_SONNET_MODEL',
    'ANTHROPIC_DEFAULT_SONNET_MODEL_NAME',
    'ANTHROPIC_DEFAULT_SONNET_MODEL_DESCRIPTION',
    'ANTHROPIC_DEFAULT_HAIKU_MODEL',
    'ANTHROPIC_DEFAULT_HAIKU_MODEL_NAME',
    'ANTHROPIC_DEFAULT_HAIKU_MODEL_DESCRIPTION',
    'CLAUDE_CODE_DISABLE_1M_CONTEXT',
    'CLAUDE_CODE_MAX_CONTEXT_TOKENS',
    'CLAUDE_CODE_MAX_OUTPUT_TOKENS',
    'CLAUDE_CODE_AUTO_COMPACT_WINDOW',
)


def _attach_claude(session, state):
    root_url, _, api_key, model, ctx, preset = _session_fields(session)
    path = _claude_path()
    data = _read_json_obj(path)
    had_env = isinstance(data.get('env'), dict)
    env = data.setdefault('env', {})
    if state.get('claude_backup') is None:
        state['claude_backup'] = {
            'env': {k: env[k] for k in _CLAUDE_ENV_KEYS if k in env},
            'had_env': had_env,
            'has_model': 'model' in data,
            'model': data.get('model'),
        }
    display_name = f'Kinfer {model} ({preset})'
    display_desc = f'Qwen4-35B-A3B on Kaggle Dual-T4 ({ctx // 1024}K context)'
    updates = {
        'ANTHROPIC_BASE_URL': root_url,
        'ANTHROPIC_AUTH_TOKEN': api_key,
        'ANTHROPIC_API_KEY': '',
        'ANTHROPIC_MODEL': model,
        'ANTHROPIC_DEFAULT_OPUS_MODEL': model,
        'ANTHROPIC_DEFAULT_OPUS_MODEL_NAME': display_name,
        'ANTHROPIC_DEFAULT_OPUS_MODEL_DESCRIPTION': display_desc,
        'ANTHROPIC_DEFAULT_SONNET_MODEL': model,
        'ANTHROPIC_DEFAULT_SONNET_MODEL_NAME': display_name,
        'ANTHROPIC_DEFAULT_SONNET_MODEL_DESCRIPTION': display_desc,
        'ANTHROPIC_DEFAULT_HAIKU_MODEL': model,
        'ANTHROPIC_DEFAULT_HAIKU_MODEL_NAME': display_name,
        'ANTHROPIC_DEFAULT_HAIKU_MODEL_DESCRIPTION': display_desc,
        'CLAUDE_CODE_DISABLE_1M_CONTEXT': '1',
        'CLAUDE_CODE_MAX_CONTEXT_TOKENS': str(ctx),
        'CLAUDE_CODE_MAX_OUTPUT_TOKENS': '16384',
    }
    if ctx >= 100000:
        updates['CLAUDE_CODE_AUTO_COMPACT_WINDOW'] = str(ctx)
    else:
        env.pop('CLAUDE_CODE_AUTO_COMPACT_WINDOW', None)
    env.update(updates)
    data['model'] = model
    _write_json_obj(path, data)
    return {
        'client': 'claude',
        'config': str(path),
        'usage': f'claude -> {display_name} (CLI + Claude Desktop Code)',
    }


def _detach_claude(state):
    path = _claude_path()
    backup_raw = state.get('claude_backup')
    if isinstance(backup_raw, dict) and 'env' in backup_raw and isinstance(backup_raw['env'], dict):
        env_backup = backup_raw['env']
        had_env = bool(backup_raw.get('had_env', True))
        has_model = bool(backup_raw.get('has_model', False))
        orig_model = backup_raw.get('model')
    else:
        env_backup = backup_raw if isinstance(backup_raw, dict) else {}
        had_env = True
        has_model = False
        orig_model = None

    if path.is_file():
        data = _read_json_obj(path)
        env = data.get('env')
        if isinstance(env, dict):
            for k in _CLAUDE_ENV_KEYS:
                env.pop(k, None)
            env.update(env_backup)
            if not env and not had_env:
                data.pop('env', None)
        if has_model:
            data['model'] = orig_model
        else:
            data.pop('model', None)
        _write_json_obj(path, data)
    state['claude_backup'] = None
    return {'client': 'claude', 'detached': True, 'config': str(path)}


def _remove_from_client_config(name, state):
    if name == 'opencode':
        return _detach_opencode()
    if name == 'codex':
        return _detach_codex(state)
    if name == 'pi':
        return _detach_pi()
    return _detach_claude(state)


def attach_client(name, session):
    """Attach a supported coding CLI to the active Kinfer session and remember it for auto-sync."""
    if name not in CLIENTS:
        raise ValueError(f'Unknown client {name!r}. Choose from: {", ".join(CLIENTS)}')
    state = load_connected()
    if name == 'opencode':
        res = _attach_opencode(session)
    elif name == 'codex':
        res = _attach_codex(session, state)
    elif name == 'pi':
        res = _attach_pi(session)
    else:
        res = _attach_claude(session, state)
    if name not in state['clients']:
        state['clients'].append(name)
    state['active'] = True
    _save_connected(state)
    return res


def detach_client(name):
    """Remove Kinfer's config entry from a client and forget it from auto-sync."""
    if name not in CLIENTS:
        raise ValueError(f'Unknown client {name!r}. Choose from: {", ".join(CLIENTS)}')
    state = load_connected()
    res = _remove_from_client_config(name, state)
    state['clients'] = [c for c in state['clients'] if c != name]
    if not state['clients']:
        state['active'] = False
    _save_connected(state)
    return res


def suspend_connected_clients(force=False):
    """Hide Kinfer from all connected clients when no server is running, keeping them queued for auto-sync."""
    state = load_connected()
    clients = list(state.get('clients') or [])
    if not clients or (not state.get('active') and not force):
        return []
    results = []
    for name in clients:
        if name in CLIENTS:
            results.append(_remove_from_client_config(name, state))
    state['active'] = False
    _save_connected(state)
    return results


def sync_connected_clients(session):
    """Re-apply the new tunnel URL and API key to all previously connected clients."""
    state = load_connected()
    results = []
    for name in list(state['clients']):
        if name in CLIENTS:
            results.append(attach_client(name, session))
    return results
