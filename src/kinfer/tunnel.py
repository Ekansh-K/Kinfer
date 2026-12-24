"""Managed Cloudflare Quick Tunnel for Kinfer."""
from . import __version__
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

from .common import (
    event,
    popen_session_kwargs,
    read_json,
    request_json,
    sha256_file,
    terminate_process,
    write_json,
)


CLOUDFLARED_VERSION = '2026.12.2'
CLOUDFLARED_ASSETS = {
    ('linux', 'amd64'): {
        'url': f'https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-linux-amd64',
        'sha256': '758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2',
        'archive': None,
    },
    ('linux', 'arm64'): {
        'url': f'https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-linux-arm64',
        'sha256': '4dcab96c353485a9b7f3919c2762f2875560553469460c821a696b6f16e2d947',
        'archive': None,
    },
    ('darwin', 'amd64'): {
        'url': f'https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-darwin-amd64.tgz',
        'sha256': '9baf2bba0c2d8e7cf4e78e7a452cd69a045d4c02d4b46e2267d2bb8e5230bbe7',
        'archive': 'tgz',
    },
    ('darwin', 'arm64'): {
        'url': f'https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-darwin-arm64.tgz',
        'sha256': 'fc141a98e7ea45a691b9c5b72fde614b1e5f17bf4ae3e499084a8da6d6595082',
        'archive': 'tgz',
    },
    ('windows', 'amd64'): {
        'url': f'https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-windows-amd64.exe',
        'sha256': '6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264',
        'archive': None,
    },
    ('windows', 'arm64'): {
        'url': f'https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/cloudflared-windows-amd64.exe',
        'sha256': '6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264',
        'archive': None,
    },
}
CLOUDFLARED_URL = CLOUDFLARED_ASSETS[('linux', 'amd64')]['url']
TRYCLOUDFLARE_RE = re.compile(r'https://[a-z0-9-]+\.trycloudflare\.com')
METRICS_SERVER_RE = re.compile(r'Starting metrics server on (127\.0\.0\.1:\d+)/metrics')


def _platform_key():
    plat = sys.platform.lower()
    if plat.startswith('linux'):
        os_name = 'linux'
    elif plat == 'darwin':
        os_name = 'darwin'
    elif plat in ('win32', 'cygwin', 'msys'):
        os_name = 'windows'
    else:
        os_name = plat

    machine = platform.machine().lower()
    if machine in ('x86_64', 'amd64', 'x64'):
        arch = 'amd64'
    elif machine in ('aarch64', 'arm64'):
        arch = 'arm64'
    else:
        arch = machine
    return os_name, arch


def _is_safe_regular_tar_member(member):
    if not member.isfile() or member.issym() or member.islnk() or member.isdev():
        return False
    name = member.name
    if not name or '\x00' in name or name.startswith(('/', '\\')):
        return False
    rel = Path(name.replace('\\', '/'))
    if rel.is_absolute() or '..' in rel.parts:
        return False
    return True


def _download_verified_temp(url, expected_sha256, dest_dir, prefix, suffix='.part', timeout=120):
    dest_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=str(dest_dir))
    part = Path(tmp_name)
    try:
        req = urllib.request.Request(url, headers={'User-Agent': f'kinfer/{__version__}'})
        with os.fdopen(fd, 'wb') as dst:
            fd = -1
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                shutil.copyfileobj(resp, dst, length=1024 * 1024)
        digest = sha256_file(part)
        if digest != expected_sha256:
            raise RuntimeError(f'SHA-256 mismatch for {url}: got {digest}, expected {expected_sha256}')
        return part
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        part.unlink(missing_ok=True)
        raise


def _extract_tar_binary(tar_path, dest_dir, wanted_names):
    """Safely extract specific regular-file basenames from a verified .tgz archive."""
    extracted = {}
    created_temps = []
    try:
        with tarfile.open(tar_path, 'r:gz') as archive:
            for member in archive.getmembers():
                if not member.name:
                    continue
                if member.name.startswith(('/', '\\')) or '\x00' in member.name:
                    raise RuntimeError(f'Unexpected archive member path: {member.name}')
                rel = Path(member.name.replace('\\', '/'))
                if rel.is_absolute() or '..' in rel.parts:
                    raise RuntimeError(f'Unexpected archive member path: {member.name}')
                if rel.name not in wanted_names:
                    continue
                if not _is_safe_regular_tar_member(member):
                    raise RuntimeError(f'Archive member {member.name} is not a regular file')
                if rel.name in extracted:
                    continue
                src = archive.extractfile(member)
                if src is None:
                    raise RuntimeError(f'Unable to read archive member: {member.name}')
                fd, tmp_name = tempfile.mkstemp(prefix=f'{rel.name}-', suffix='.bin', dir=str(dest_dir))
                tmp_path = Path(tmp_name)
                created_temps.append(tmp_path)
                try:
                    with src, os.fdopen(fd, 'wb') as dst:
                        fd = -1
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
                finally:
                    if fd >= 0:
                        os.close(fd)
                if os.name != 'nt':
                    tmp_path.chmod(0o755)
                extracted[rel.name] = tmp_path
        missing = sorted(set(wanted_names) - set(extracted))
        if missing:
            raise RuntimeError(f'Archive missing required binaries: {missing}')
        return extracted
    except BaseException:
        for tmp_path in created_temps:
            tmp_path.unlink(missing_ok=True)
        raise


def _is_runnable(path, os_name):
    return path.is_file() and (os_name == 'windows' or os.access(path, os.X_OK))


def _is_windows():
    return os.name == 'nt'


def _safe_which(name):
    """shutil.which() wrapper that ignores current-working-directory matches on Windows."""
    found = shutil.which(name)
    if not found:
        return None
    if _is_windows():
        try:
            if Path(found).resolve().parent == Path.cwd().resolve():
                return None
        except OSError:
            pass
    return found


def ensure_cloudflared(scratch):
    """Return a runnable cloudflared binary path, downloading the pinned release if needed."""
    existing = _safe_which('cloudflared')
    if existing:
        return Path(existing)
    key = _platform_key()
    asset = CLOUDFLARED_ASSETS.get(key)
    if asset is None:
        raise RuntimeError(f'Unsupported platform for cloudflared: {key[0]}/{key[1]}')
    os_name, _ = key
    bin_dir = Path(scratch) / 'bin'
    dest = bin_dir / ('cloudflared.exe' if os_name == 'windows' else 'cloudflared')
    marker = bin_dir / '.cloudflared.sha256.json'

    if _is_runnable(dest, os_name):
        if asset['archive'] is None:
            if sha256_file(dest) == asset['sha256']:
                return dest
        elif marker.is_file():
            try:
                meta = read_json(marker)
                if (
                    meta.get('version') == CLOUDFLARED_VERSION
                    and meta.get('archive_sha256') == asset['sha256']
                    and meta.get('binary_sha256')
                    and sha256_file(dest) == meta['binary_sha256']
                ):
                    return dest
            except (OSError, ValueError, KeyError):
                pass

    event('tunnel_download_start', url=asset['url'], version=CLOUDFLARED_VERSION)
    part = _download_verified_temp(asset['url'], asset['sha256'], bin_dir, prefix='cloudflared-')
    try:
        if asset['archive'] == 'tgz':
            extracted = _extract_tar_binary(part, bin_dir, {'cloudflared'})
            bin_tmp = extracted['cloudflared']
            try:
                binary_sha = sha256_file(bin_tmp)
                bin_tmp.replace(dest)
                write_json(marker, {
                    'version': CLOUDFLARED_VERSION,
                    'archive_sha256': asset['sha256'],
                    'binary_sha256': binary_sha,
                })
            except BaseException:
                bin_tmp.unlink(missing_ok=True)
                raise
            part.unlink(missing_ok=True)
        else:
            if os.name != 'nt':
                part.chmod(0o755)
            part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    event('tunnel_download_complete', path=str(dest), bytes=dest.stat().st_size, sha256=asset['sha256'])
    return dest


class CloudflareTunnel:
    """Supervises a cloudflared quick tunnel pointing at a local HTTP server."""

    def __init__(self, target_url, scratch, output, startup_timeout=60, verify_timeout=45):
        self.target_url = target_url.rstrip('/')
        self.scratch = Path(scratch)
        self.output = Path(output)
        self.startup_timeout = startup_timeout
        self.verify_timeout = verify_timeout
        self.log_path = self.output / 'cloudflared.log'
        self.binary = None
        self.process = None
        self.handle = None
        self.url = None
        self.metrics_url = None

    def close(self):
        if self.process and self.process.poll() is None:
            terminate_process(self.process, force=False)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                terminate_process(self.process, force=True)
                self.process.wait(timeout=5)
        self.process = None
        if self.handle:
            self.handle.close()
            self.handle = None

    def connect(self):
        for delay in (10, 20, 40, 60, 90, 120, 0):
            try:
                self._connect_once()
                return
            except RuntimeError as exc:
                self.close()
                if not delay or 'status 429' not in str(exc):
                    raise
                event('tunnel_rate_limited', retry_seconds=delay)
                time.sleep(delay)

    def _connect_once(self):
        self.close()
        self.metrics_url = None
        if self.binary is None:
            self.binary = ensure_cloudflared(self.scratch)
        self.output.mkdir(parents=True, exist_ok=True)
        self.handle = self.log_path.open('w', encoding='utf-8', errors='replace')
        cmd = [
            str(self.binary), 'tunnel', '--no-autoupdate',
            '--protocol', 'http2', '--metrics', '127.0.0.1:0', '--url', self.target_url,
        ]
        env = dict(os.environ)
        if not env.get('TUNNEL_POST_QUANTUM'):
            env['TUNNEL_POST_QUANTUM'] = 'true'
        env['GODEBUG'] = ''
        self.process = subprocess.Popen(
            cmd, stdout=self.handle, stderr=subprocess.STDOUT, env=env, **popen_session_kwargs(),
        )
        deadline = time.monotonic() + self.startup_timeout
        found_url = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                tail = self.log_path.read_text(encoding='utf-8', errors='replace')[-2000:]
                raise RuntimeError(f'cloudflared exited ({self.process.returncode}):\n{tail}')
            text = self.log_path.read_text(encoding='utf-8', errors='replace')
            if self.metrics_url is None:
                metrics_match = METRICS_SERVER_RE.search(text)
                if metrics_match:
                    self.metrics_url = f'http://{metrics_match.group(1)}/metrics'
            match = TRYCLOUDFLARE_RE.search(text)
            if match:
                found_url = match.group(0)
                break
            time.sleep(0.25)
        if not found_url:
            self.close()
            tail = self.log_path.read_text(encoding='utf-8', errors='replace')[-2000:]
            raise TimeoutError(f'cloudflared did not publish a URL within {self.startup_timeout}s:\n{tail}')

        self.url = found_url
        event('tunnel_connected', transport='cloudflare')

    def verify(self):
        # Only announce the URL after the origin has passed its own startup checks.
        found_url = self.url
        # Wait for public DNS and edge routing to serve /health cleanly.
        verify_deadline = time.monotonic() + self.verify_timeout
        verified = False
        while time.monotonic() < verify_deadline:
            if self.process.poll() is not None:
                break
            try:
                if request_json(found_url + '/health', timeout=5).get('status') == 'ok':
                    verified = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if self.process.poll() is not None:
            raise RuntimeError('cloudflared exited before tunnel verification')
        event(
            'tunnel_ready',
            url=found_url,
            base_url=found_url + '/v1',
            transport='cloudflare',
            health_verified=verified,
        )
        return found_url

    def start(self):
        try:
            self.connect()
            return self.verify()
        except BaseException:
            self.close()
            raise

    def ensure_alive(self):
        """Restart cloudflared if it exited unexpectedly; returns True if restarted."""
        if self.process is None or self.process.poll() is not None:
            event('tunnel_restarting', previous_url=self.url)
            self.start()
            return True
        return False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.close()
