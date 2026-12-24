"""Standalone Kaggle CLI detection, auto-installation, and multi-account authentication."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

from .common import ensure_private_dir, popen_session_kwargs, terminate_process, write_private_text


USER_CONFIG_DIR = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config')) / 'kinfer'
DEFAULT_ACCOUNTS_FILE = USER_CONFIG_DIR / 'accounts.env'
DEFAULT_SESSION_FILE = USER_CONFIG_DIR / 'session.json'


def _unquote_env_value(raw):
    raw = (raw or '').strip()
    if raw.startswith(('"', "'")):
        end = raw.find(raw[0], 1)
        if end < 0:
            return ''
        return raw[1:end]
    return re.split(r'\s+#', raw, maxsplit=1)[0].strip()


def _parse_env_tokens(path):
    """Parse numbered KAGGLE_API_TOKEN_<n> or KAGGLE_API_TOKEN entries from an env file."""
    accounts = {}
    if not path or not Path(path).is_file():
        return accounts
    for line in Path(path).read_text(encoding='utf-8-sig', errors='replace').splitlines():
        m = re.match(r'\s*(?:export\s+)?(KAGGLE_API_TOKEN(?:_(\d+))?)\s*=\s*(.*?)\s*$', line)
        if not m:
            continue
        var, num, raw = m.group(1), m.group(2), m.group(3)
        val = _unquote_env_value(raw)
        if not val:
            continue
        slot = str(int(num)) if num else '1'
        accounts[slot] = {'variable': var, 'token': val, 'source': str(path)}
    return accounts


def accounts_file_path():
    override = os.environ.get('KINFER_ACCOUNTS_FILE')
    return Path(override).expanduser() if override else DEFAULT_ACCOUNTS_FILE


def load_accounts():
    """Load configured Kaggle accounts from user config or environment."""
    primary = accounts_file_path()
    accounts = _parse_env_tokens(primary)

    # Also accept KAGGLE_API_TOKEN_<n> / KAGGLE_API_TOKEN from current shell environment.
    for key, val in os.environ.items():
        if not val:
            continue
        m = re.match(r'^KAGGLE_API_TOKEN(?:_(\d+))?$', key)
        if m:
            slot = str(int(m.group(1))) if m.group(1) else '1'
            accounts.setdefault(slot, {'variable': key, 'token': val.strip(), 'source': 'env'})

    return accounts


def _validate_single_line_secret(val, label='Token'):
    if any(ch in val for ch in ('\r', '\n', '\x00')):
        raise ValueError(f'{label} must not contain newline or NUL characters')
    return val


def save_accounts(accounts, path=None):
    """Persist numbered Kaggle API tokens to ~/.config/kinfer/accounts.env with 0600 permissions."""
    dest = Path(path) if path else accounts_file_path()
    ensure_private_dir(dest.parent)
    lines = ['# Kinfer Kaggle API tokens (chmod 600). Never commit this file.']
    for slot in sorted(accounts, key=lambda x: int(x)):
        token = _validate_single_line_secret(accounts[slot]['token'].strip(), f'Kaggle token {slot}')
        lines.append(f'KAGGLE_API_TOKEN_{slot}={token}')
    write_private_text(dest, '\n'.join(lines) + '\n')
    return dest


def add_account(token, slot=None):
    """Validate and save a Kaggle API token (KGAT_... or username:key) under a numbered slot."""
    token = normalize_token(token)
    if not token:
        raise ValueError('Kaggle API token cannot be empty')
    username = validate_token(token)
    accounts = load_accounts()
    # Persist into user config file cleanly even if previous accounts came from fallback.
    clean = {k: {'variable': f'KAGGLE_API_TOKEN_{k}', 'token': v['token']} for k, v in accounts.items()}
    if slot is None:
        next_num = (max((int(k) for k in clean), default=0) + 1)
        slot = str(next_num)
    else:
        slot = str(int(slot))
    clean[slot] = {'variable': f'KAGGLE_API_TOKEN_{slot}', 'token': token}
    saved = save_accounts(clean)
    return {'account': slot, 'username': username, 'saved_to': str(saved)}


def remove_account(slot):
    slot = str(int(slot))
    accounts = load_accounts()
    if slot not in accounts:
        raise KeyError(f'Account {slot} is not configured')
    del accounts[slot]
    save_accounts(accounts)
    return slot


def redact_secrets(text, accounts=None, extra_secrets=None):
    if not text:
        return text
    secrets_to_scrub = []
    if accounts:
        for entry in accounts.values():
            tok = entry.get('token')
            if tok:
                secrets_to_scrub.append(tok)
    if extra_secrets:
        for tok in extra_secrets:
            if tok:
                secrets_to_scrub.append(str(tok))
    for tok in secrets_to_scrub:
        text = text.replace(tok, '[REDACTED]')
        if ':' in tok and not tok.startswith(('KGAT_', 'sk-kinfer-')):
            _, key_part = tok.split(':', 1)
            key_part = key_part.strip()
            if len(key_part) >= 8:
                text = text.replace(key_part, '[REDACTED]')
    text = re.sub(r'\bKGAT_[A-Za-z0-9_-]+', '[REDACTED]', text)
    text = re.sub(r'\bsk-kinfer-[A-Za-z0-9_-]+', '[REDACTED]', text)
    return text


def normalize_token(raw):
    """Clean a pasted Kaggle token (strips quotes and optional KEY= or export prefixes)."""
    val = (raw or '').strip()
    _validate_single_line_secret(val, 'Kaggle API token')
    if val.startswith('export '):
        val = val[len('export '):].strip()
    m = re.match(r'^KAGGLE_API_TOKEN(?:_[0-9]+)?\s*=\s*(.+)$', val)
    if m:
        val = m.group(1).strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        val = val[1:-1].strip()
    return val


@lru_cache(maxsize=4)
def _kaggle_cli_works(cli):
    """Return True if the candidate kaggle binary imports cleanly and is >= 1.8 (supports KGAT_ tokens)."""
    try:
        res = subprocess.run(
            [cli, '--version'], capture_output=True, text=True,
            encoding='utf-8', errors='replace', timeout=15,
        )
        if res.returncode != 0:
            return False
        m = re.search(r'(\d+)\.(\d+)', (res.stdout or '') + ' ' + (res.stderr or ''))
        if m and (int(m.group(1)), int(m.group(2))) < (1, 8):
            return False
        return True
    except Exception:
        return False


def find_kaggle_cli():
    """Return path to a working kaggle CLI binary, preferring Kinfer's own venv."""
    names = ('kaggle.exe', 'kaggle') if os.name == 'nt' else ('kaggle',)
    candidates = []
    # Check Kinfer's own venv first (do NOT .resolve() sys.executable, which follows symlinks out of the venv).
    for base in (Path(sys.executable).parent, Path(sys.executable).resolve().parent):
        for name in names:
            candidates.append(base / name)
    which = shutil.which('kaggle')
    if which:
        candidates.append(Path(which))
    if os.name != 'nt':
        candidates += [Path.home() / '.local/bin/kaggle', Path('/usr/local/bin/kaggle')]

    seen = set()
    for cand in candidates:
        key = str(cand)
        if key in seen or not cand.is_file():
            continue
        seen.add(key)
        if os.name != 'nt' and not os.access(cand, os.X_OK):
            continue
        if _kaggle_cli_works(key):
            return key
    return None


def install_kaggle_cli():
    """Install the kaggle CLI (with six, which kaggle>=2 imports) using uv or pip."""
    uv = shutil.which('uv')
    pkg_specs = ['kaggle>=2.0,<3', 'six>=1.16,<2']
    candidates = []
    if uv:
        candidates.append([uv, 'pip', 'install', '--python', sys.executable, *pkg_specs])
        candidates.append([uv, 'tool', 'install', '--force', '--with', 'six>=1.16,<2', 'kaggle>=2.0,<3'])
    candidates.append([sys.executable, '-m', 'pip', 'install', '--quiet', *pkg_specs])
    candidates.append([sys.executable, '-m', 'pip', 'install', '--user', '--quiet', *pkg_specs])

    last_err = ''
    for cmd in candidates:
        res = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
        if res.returncode == 0:
            _kaggle_cli_works.cache_clear()
            cli = find_kaggle_cli()
            if cli:
                return cli
        last_err = (res.stdout + '\n' + res.stderr).strip()[-600:]
    raise RuntimeError(f'Failed to install kaggle CLI automatically:\n{last_err}')


def ensure_kaggle_cli(auto_install=True):
    cli = find_kaggle_cli()
    if cli:
        return cli
    if not auto_install:
        raise RuntimeError('Kaggle CLI is missing or broken. Run `kinfer setup` or `uv tool install --with six kaggle`.')
    return install_kaggle_cli()


def _account_env(token, profile_dir):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith('KAGGLE_')}
    env.update(
        KAGGLE_CONFIG_DIR=str(profile_dir),
        HOME=str(profile_dir),
        USERPROFILE=str(profile_dir),
        PYTHONIOENCODING='utf-8',
        PYTHONUTF8='1',
        PYTHONUNBUFFERED='1',
    )
    if ':' in token and not token.startswith('KGAT_'):
        user, key = token.split(':', 1)
        env['KAGGLE_USERNAME'] = user.strip()
        env['KAGGLE_KEY'] = key.strip()
    else:
        env['KAGGLE_API_TOKEN'] = token
    return env


def validate_token(token):
    """Verify a Kaggle token in an isolated temp config dir and return its username."""
    token = normalize_token(token)
    if not token:
        raise RuntimeError('Kaggle token is empty.')
    cli = ensure_kaggle_cli(auto_install=False)
    with tempfile.TemporaryDirectory(prefix='kinfer-kaggle-') as profile:
        env = _account_env(token, profile)
        res = subprocess.run(
            [cli, 'config', 'view'], env=env, capture_output=True, text=True,
            encoding='utf-8', errors='replace', timeout=60,
        )
        match = re.search(r'(?im)^\s*-\s*username:\s*(\S+)', res.stdout)
        if res.returncode or not match or match.group(1) == 'None':
            detail = redact_secrets(res.stderr or res.stdout, extra_secrets=[token]).strip()[-400:]
            raise RuntimeError(f'Kaggle token did not authenticate: {detail}')
        return match.group(1)


def run_kaggle(account, arguments, timeout=120, stop_when=None):
    """Run a kaggle CLI command for a numbered account in an isolated temp profile."""
    accounts = load_accounts()
    slot = str(account)
    if slot not in accounts:
        avail = ', '.join(sorted(accounts, key=int)) if accounts else 'none'
        raise RuntimeError(f'Kaggle account {slot} is not configured (available: {avail}). Run `kinfer setup`.')
    cli = ensure_kaggle_cli(auto_install=False)
    token = accounts[slot]['token']
    with tempfile.TemporaryDirectory(prefix='kinfer-kaggle-') as profile:
        env = _account_env(token, profile)
        if stop_when is not None:
            import threading
            proc = subprocess.Popen(
                [cli, *arguments], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', bufsize=1, **popen_session_kwargs(),
            )
            chunks = []
            done = threading.Event()

            def _reader():
                try:
                    for line in proc.stdout:
                        chunks.append(line)
                        if stop_when(line):
                            done.set()
                            terminate_process(proc, force=False)
                            break
                except OSError:
                    pass
                finally:
                    done.set()

            thread = threading.Thread(target=_reader, daemon=True)
            thread.start()
            if not done.wait(timeout=timeout):
                terminate_process(proc, force=False)
                if not done.wait(timeout=5):
                    terminate_process(proc, force=True)
                    done.wait(timeout=3)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                terminate_process(proc, force=True)
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
            thread.join(timeout=2)
            out = redact_secrets(''.join(chunks), accounts)
            return subprocess.CompletedProcess(proc.args, proc.returncode or 0, out, '')

        proc = subprocess.Popen(
            [cli, *arguments], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', errors='replace', **popen_session_kwargs(),
        )
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            terminate_process(proc, force=False)
            try:
                out, err = proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                terminate_process(proc, force=True)
                out, err = proc.communicate(timeout=5)
        out = redact_secrets(out, accounts)
        err = redact_secrets(err, accounts)
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def parse_gpu_remaining_hours(quota_stdout):
    """Parse remaining GPU hours from `kaggle quota` table output."""
    for line in quota_stdout.splitlines():
        if re.match(r'^\s*GPU\b', line):
            parts = line.split()
            if len(parts) >= 4:
                m = re.match(r'^([0-9]+(?:\.[0-9]+)?)h$', parts[2])
                if m:
                    return float(m.group(1))
    return None


def inspect_account(slot):
    """Fetch username and live GPU quota for one account."""
    accounts = load_accounts()
    token = (accounts.get(str(slot)) or {}).get('token')
    try:
        username = validate_token(token)
        res = run_kaggle(slot, ['quota'], timeout=45)
        gpu_rem = parse_gpu_remaining_hours(res.stdout)
        return {
            'account': str(slot),
            'username': username,
            'ok': res.returncode == 0 and username is not None,
            'gpu_remaining_hours': gpu_rem,
            'raw': res.stdout.strip(),
        }
    except Exception as exc:
        return {
            'account': str(slot),
            'username': None,
            'ok': False,
            'gpu_remaining_hours': None,
            'error': redact_secrets(str(exc), accounts=accounts, extra_secrets=[token] if token else None),
        }


def inspect_all_accounts():
    """Fetch username and live GPU quota for all configured accounts in parallel."""
    accounts = load_accounts()
    slots = sorted(accounts, key=int)
    if not slots:
        return []
    with ThreadPoolExecutor(max_workers=min(5, len(slots))) as pool:
        return list(pool.map(inspect_account, slots))


def pick_best_account(preferred=None, infos=None):
    """Pick the configured account with the most remaining GPU quota."""
    if infos is None:
        infos = inspect_all_accounts()
    healthy = [x for x in infos if x.get('ok') and (x.get('gpu_remaining_hours') or 0) > 0.5]
    if not healthy:
        healthy = [x for x in infos if x.get('ok')]
    if not healthy:
        raise RuntimeError('No authenticated Kaggle accounts available. Run `kinfer setup` to add an API token.')
    if preferred and any(x['account'] == str(preferred) for x in healthy):
        best_hours = max((x.get('gpu_remaining_hours') or 0.0) for x in healthy)
        pref = next(x for x in healthy if x['account'] == str(preferred))
        if (pref.get('gpu_remaining_hours') or 0.0) >= max(2.0, best_hours - 2.0):
            return pref['account']
    healthy.sort(key=lambda x: (x.get('gpu_remaining_hours') or -1.0), reverse=True)
    return healthy[0]['account']
