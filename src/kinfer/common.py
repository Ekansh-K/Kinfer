"""Shared I/O, hashing, process execution, HTTP helpers, and Kinfer v2 invariants."""
from . import __version__
from contextlib import contextmanager
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
import urllib.parse
import urllib.request


MIN_CONTEXT_TOKENS = 65536
DEFAULT_SERVED_MODEL_NAME = 'kinfer-Qwen4-35B'
PACKAGE_DIR = Path(__file__).resolve().parent


def config_dir(root=None):
    """Locate Kinfer configs, preferring an explicit repo root and falling back to package data."""
    if root is not None:
        for candidate in (Path(root) / 'src/kinfer/configs', Path(root) / 'configs'):
            if (candidate / 'protocol.json').is_file():
                return candidate
    return PACKAGE_DIR / 'configs'


def config_path(rel, root=None):
    """Resolve a config relative path (e.g. 'protocol.json' or 'configs/protocol.json')."""
    text = str(rel)
    if text.startswith('configs/'):
        text = text[len('configs/'):]
    return config_dir(root) / text


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    _replace_with_retry(temporary, path)


def _is_windows():
    return os.name == 'nt'


def ensure_private_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if not _is_windows():
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    return path


def default_cache_dir():
    base = os.environ.get('XDG_CACHE_HOME')
    if base:
        return Path(base).expanduser() / 'kinfer'
    if _is_windows():
        local_app = os.environ.get('LOCALAPPDATA')
        if local_app:
            return Path(local_app) / 'kinfer' / 'cache'
    return Path.home() / '.cache' / 'kinfer'


def _replace_with_retry(src, dst):
    """Atomic replace with bounded retry on Windows for transient AV/editor read locks."""
    for attempt in range(5):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if not _is_windows() or attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def write_private_text(path, text):
    """Atomically write UTF-8 text creating the file with 0600 permissions before writing bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp')
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, 'O_NOFOLLOW'):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, 0o600)
    try:
        if not _is_windows() and hasattr(os, 'fchmod'):
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as fh:
            fd = -1
            fh.write(text)
        _replace_with_retry(tmp, path)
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
    return path


def write_private_json(path, value):
    return write_private_text(path, json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def validate_http_url(url, *, require_https=False):
    parsed = urllib.parse.urlparse(str(url or ''))
    allowed = ('https',) if require_https else ('http', 'https')
    if parsed.scheme.lower() not in allowed or not parsed.netloc:
        raise ValueError(f'Invalid or disallowed URL scheme: {url!r}')
    return str(url)


def append_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + '\n')
        handle.flush()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def event(kind, **values):
    print(json.dumps({'event': kind, 'time': time.time(), **values}), flush=True)


class DeadlineExceeded(RuntimeError):
    """Separate from socket timeouts so HTTP retry loops cannot swallow hard deadlines."""


@contextmanager
def absolute_deadline(seconds, label, report=None, on_timeout=None):
    """Main-thread Linux SIGALRM deadline; slow keepalives cannot extend it."""
    if seconds <= 0:
        raise ValueError('Deadline must be positive')
    previous = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()
    owns_timer = not old_timer[0] or seconds < old_timer[0]

    def expired(*_):
        if report:
            write_json(report, {'label': label, 'limit_seconds': seconds,
                                'status': 'absolute_deadline_exceeded'})
        event('absolute_deadline_exceeded', label=label, limit_seconds=seconds)
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        if on_timeout:
            on_timeout()
        raise DeadlineExceeded(f'{label} exceeded absolute deadline of {seconds} seconds')

    if owns_timer:
        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        if owns_timer:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            if old_timer[0]:
                remaining = max(0.001, old_timer[0] - (time.monotonic() - started))
                signal.setitimer(signal.ITIMER_REAL, remaining, old_timer[1])


def popen_session_kwargs():
    """Cross-platform subprocess kwargs for isolating child process groups."""
    if os.name == 'nt':
        return {'creationflags': getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)}
    return {'start_new_session': True}


def terminate_process(process, force=False):
    """Terminate or kill a Popen process (and its process group on POSIX) without Unix-only crashes on Windows."""
    if process is None or process.poll() is not None:
        return
    if hasattr(os, 'killpg'):
        sig = getattr(signal, 'SIGKILL', signal.SIGTERM) if force else signal.SIGTERM
        try:
            os.killpg(process.pid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        if force:
            process.kill()
        else:
            process.terminate()
    except OSError:
        pass


def command(args, log, timeout=1800, env=None, cwd=None, progress=None):
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with Path(log).open('a') as handle:
        process = subprocess.Popen([str(x) for x in args], stdout=handle, stderr=subprocess.STDOUT,
                                   env=env, cwd=cwd, **popen_session_kwargs())
        try:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    wait_s = min(60, max(0, deadline - time.monotonic())) if progress else timeout
                    code = process.wait(timeout=wait_s)
                    break
                except subprocess.TimeoutExpired:
                    if not progress:
                        raise
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(process.args, timeout) from None
                    with Path(log).open('rb') as recent:
                        recent.seek(max(0, recent.seek(0, 2) - 2000))
                        tail = recent.read().decode(errors='replace')
                    event(progress, pid=process.pid, log=Path(log).name, recent_output=tail)
        except BaseException:
            try:
                terminate_process(process, force=False)
                process.wait(timeout=10)
            except Exception:
                pass
            finally:
                terminate_process(process, force=True)
                try:
                    process.wait(timeout=5)
                except Exception:
                    pass
            raise
    if code:
        tail = Path(log).read_text(encoding='utf-8', errors='replace')[-10000:]
        raise RuntimeError(f'Command failed ({code}): {args[0]}\n{tail}')


def redact_args(args):
    """Return a copy of a CLI argument list with secret flag values replaced by '***'."""
    out = list(args)
    for idx, token in enumerate(out):
        if token in ('--api-key', '--admin-token', '--auth-key') and idx + 1 < len(out):
            out[idx + 1] = '***'
        elif any(token.startswith(p) for p in ('--api-key=', '--admin-token=', '--auth-key=')):
            flag, _ = token.split('=', 1)
            out[idx] = f'{flag}=***'
    return out


def request_json(url, body=None, timeout=1800, headers=None):
    validate_http_url(url)
    payload = None if body is None else json.dumps(body).encode()
    req_headers = {'User-Agent': f'kinfer/{__version__}'}
    if payload is not None:
        req_headers['Content-Type'] = 'application/json'
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=payload, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def stable_sample(items, count, key, seed):
    return sorted(items, key=lambda x: hashlib.sha256(
        f'{seed}:{key(x)}'.encode()).hexdigest())[:count]


def enforce_context(context):
    if type(context) is not int or context < MIN_CONTEXT_TOKENS:
        raise ValueError(f'Kinfer v2 requires context_tokens >= {MIN_CONTEXT_TOKENS}')


def enforce_sm75_kv(kv_dtype):
    """Block BF16 KV on SM75 Turing where emulated BF16 MMA is ~3.6x slower."""
    if str(kv_dtype).lower() in ('bf16', 'bf16p', 'bfloat16'):
        raise ValueError('BF16 KV cache is prohibited on SM75 Turing; use fp16/f16 or int8/q8_0')


def final_answer(message):
    content = message.get('content') or ''
    if '</think>' in content:
        content = content.rsplit('</think>', 1)[1]
    elif '<think>' in content:
        return ''
    return content.strip()
