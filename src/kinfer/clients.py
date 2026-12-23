"""Auto-attach and detach Kinfer's active server in popular coding CLIs (OpenCode, Codex CLI, Pi, Claude Code)."""
import json
import os
from pathlib import Path
import re
import shutil

from .common import DEFAULT_SERVED_MODEL_NAME
from .kaggle_auth import accounts_file_path

CODEX_START = '# >>> kinfer >>>'
CODEX_END = '# <<< kinfer <<<'

CLIENTS = {
    'opencode': {
        'label': 'OpenCode',
        'desc': 'Adds kinfer/<model> to ~/.config/opencode/opencode.json (/models)',
        'bin': 'opencode',
    },
    'codex': {
        'label': 'Codex CLI',
        'desc': 'Writes ~/.codex/kinfer.config.toml (codex -p kinfer)',
        'bin': 'codex',
    },
    'pi': {
        'label': 'Pi',
        'desc': 'Adds kinfer to ~/.pi/agent/models.json (/model)',
        'bin': 'pi',
    },
    'claude': {
        'label': 'Claude Code',
        'desc': 'Points ~/.claude/settings.json ANTHROPIC_BASE_URL at Kinfer (/v1/messages)',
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


def _atomic_write_text(path, text, private=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as fh:
        fh.write(text)
    if private:
        _chmod_private(tmp)
    os.replace(tmp, path)
    if private:
        _chmod_private(path)


def _connected_state_path():
    return accounts_file_path().parent / 'connected.json'


def load_connected():
    path = _connected_state_path()
    if not path.is_file():
        return {'clients': [], 'claude_backup': None}
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        clients = [c for c in (data.get('clients') or []) if c in CLIENTS]
        return {'clients': clients, 'claude_backup': data.get('claude_backup')}
    except Exception:
        return {'clients': [], 'claude_backup': None}


def _save_connected(state):
    path = _connected_state_path()
    payload = {
        'clients': list(state.get('clients') or []),
        'claude_backup': state.get('claude_backup'),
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
    return _codex_dir() / 'kinfer.config.toml'


def _codex_legacy_config_path():
    return _codex_dir() / 'config.toml'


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
            dirs.append(Path(local_appdata) / 'Programs' / bin_name)
        exts = ('.exe', '.cmd', '.bat', '.ps1', '')
    for directory in dirs:
        for ext in exts:
            cand = directory / f'{bin_name}{ext}'
            if cand.is_file():
                return str(cand)
    return None


def detect_clients():
    """Return status dicts for all supported clients (installed and whether Kinfer is connected)."""
    connected = set(load_connected()['clients'])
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
    return {'client': 'opencode', 'config': str(path), 'usage': f'OpenCode -> /models -> kinfer/{model}'}


def _detach_opencode():
    path = _opencode_path()
    if not path.is_file():
        return {'client': 'opencode', 'detached': True, 'config': str(path)}
    data = _read_json_obj(path)
    providers = data.get('provider')
    if isinstance(providers, dict):
        providers.pop('kinfer', None)
    _write_json_obj(path, data)
    return {'client': 'opencode', 'detached': True, 'config': str(path)}


def _strip_codex_block(text):
    normalized = text.replace('\r\n', '\n')
    pattern = re.compile(
        r'\n*' + re.escape(CODEX_START) + r'.*?' + re.escape(CODEX_END) + r'\n*',
        re.DOTALL,
    )
    cleaned = pattern.sub('\n', normalized)
    return cleaned.strip('\n')


def _cleanup_legacy_codex_config():
    """Remove any legacy inline [profiles.kinfer] block from config.toml (Codex CLI >= 0.180 rejects it)."""
    legacy = _codex_legacy_config_path()
    if not legacy.is_file():
        return
    raw = legacy.read_text(encoding='utf-8-sig')
    if CODEX_START not in raw:
        return
    body = _strip_codex_block(raw)
    _atomic_write_text(legacy, (body + '\n') if body else '', private=False)


def _attach_codex(session):
    _, base_url, api_key, model, ctx, _ = _session_fields(session)
    _cleanup_legacy_codex_config()
    path = _codex_path()
    profile_text = '\n'.join([
        CODEX_START,
        'model_provider = "kinfer"',
        f'model = {json.dumps(model)}',
        f'model_context_window = {ctx}',
        '',
        '[model_providers.kinfer]',
        'name = "Kinfer (Kaggle Dual-T4)"',
        f'base_url = {json.dumps(base_url)}',
        'wire_api = "responses"',
        f'experimental_bearer_token = {json.dumps(api_key)}',
        CODEX_END,
        '',
    ])
    _atomic_write_text(path, profile_text, private=True)
    return {'client': 'codex', 'config': str(path), 'usage': 'codex --profile kinfer'}


def _detach_codex():
    _cleanup_legacy_codex_config()
    path = _codex_path()
    if path.is_file():
        path.unlink()
    return {'client': 'codex', 'detached': True, 'config': str(path)}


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
    'ANTHROPIC_DEFAULT_SONNET_MODEL',
    'ANTHROPIC_DEFAULT_HAIKU_MODEL',
    'CLAUDE_CODE_DISABLE_1M_CONTEXT',
    'CLAUDE_CODE_MAX_CONTEXT_TOKENS',
    'CLAUDE_CODE_MAX_OUTPUT_TOKENS',
    'CLAUDE_CODE_AUTO_COMPACT_WINDOW',
)


def _attach_claude(session, state):
    root_url, _, api_key, model, ctx, _ = _session_fields(session)
    path = _claude_path()
    data = _read_json_obj(path)
    env = data.setdefault('env', {})
    if state.get('claude_backup') is None:
        state['claude_backup'] = {k: env[k] for k in _CLAUDE_ENV_KEYS if k in env}
    updates = {
        'ANTHROPIC_BASE_URL': root_url,
        'ANTHROPIC_AUTH_TOKEN': api_key,
        'ANTHROPIC_API_KEY': '',
        'ANTHROPIC_MODEL': model,
        'ANTHROPIC_DEFAULT_OPUS_MODEL': model,
        'ANTHROPIC_DEFAULT_SONNET_MODEL': model,
        'ANTHROPIC_DEFAULT_HAIKU_MODEL': model,
        'CLAUDE_CODE_DISABLE_1M_CONTEXT': '1',
        'CLAUDE_CODE_MAX_CONTEXT_TOKENS': str(ctx),
        'CLAUDE_CODE_MAX_OUTPUT_TOKENS': '16384',
    }
    if ctx >= 100000:
        updates['CLAUDE_CODE_AUTO_COMPACT_WINDOW'] = str(ctx)
    else:
        env.pop('CLAUDE_CODE_AUTO_COMPACT_WINDOW', None)
    env.update(updates)
    _write_json_obj(path, data)
    return {'client': 'claude', 'config': str(path), 'usage': f'claude (uses {model} via /v1/messages)'}


def _detach_claude(state):
    path = _claude_path()
    if path.is_file():
        data = _read_json_obj(path)
        env = data.get('env')
        if isinstance(env, dict):
            for k in _CLAUDE_ENV_KEYS:
                env.pop(k, None)
            backup = state.get('claude_backup') or {}
            env.update(backup)
        _write_json_obj(path, data)
    state['claude_backup'] = None
    return {'client': 'claude', 'detached': True, 'config': str(path)}


def attach_client(name, session):
    """Attach a supported coding CLI to the active Kinfer session and remember it for auto-sync."""
    if name not in CLIENTS:
        raise ValueError(f'Unknown client {name!r}. Choose from: {", ".join(CLIENTS)}')
    state = load_connected()
    if name == 'opencode':
        res = _attach_opencode(session)
    elif name == 'codex':
        res = _attach_codex(session)
    elif name == 'pi':
        res = _attach_pi(session)
    else:
        res = _attach_claude(session, state)
    if name not in state['clients']:
        state['clients'].append(name)
    _save_connected(state)
    return res


def detach_client(name):
    """Remove Kinfer's config entry from a client (restoring any backed-up Claude env)."""
    if name not in CLIENTS:
        raise ValueError(f'Unknown client {name!r}. Choose from: {", ".join(CLIENTS)}')
    state = load_connected()
    if name == 'opencode':
        res = _detach_opencode()
    elif name == 'codex':
        res = _detach_codex()
    elif name == 'pi':
        res = _detach_pi()
    else:
        res = _detach_claude(state)
    state['clients'] = [c for c in state['clients'] if c != name]
    _save_connected(state)
    return res


def sync_connected_clients(session):
    """Re-apply the new tunnel URL and API key to all previously connected clients."""
    state = load_connected()
    results = []
    for name in list(state['clients']):
        if name in CLIENTS:
            results.append(attach_client(name, session))
    return results
