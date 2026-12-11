"""Managed Cloudflare Quick Tunnel for exposing a local Kinfer server over HTTPS."""
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import urllib.request

from .common import event, request_json


CLOUDFLARED_URL = 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'
TRYCLOUDFLARE_RE = re.compile(r'https://[a-z0-9-]+\.trycloudflare\.com')


def ensure_cloudflared(scratch):
    """Return a runnable cloudflared binary path, downloading the official static release if needed."""
    existing = shutil.which('cloudflared')
    if existing:
        return Path(existing)
    dest = Path(scratch) / 'bin' / 'cloudflared'
    if dest.exists() and os.access(dest, os.X_OK):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix('.part')
    event('tunnel_download_start', url=CLOUDFLARED_URL)
    req = urllib.request.Request(CLOUDFLARED_URL, headers={'User-Agent': 'kinfer/2.1'})
    with urllib.request.urlopen(req, timeout=120) as resp, part.open('wb') as dst:
        shutil.copyfileobj(resp, dst, length=1024 * 1024)
    part.chmod(0o755)
    part.replace(dest)
    event('tunnel_download_complete', path=str(dest), bytes=dest.stat().st_size)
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

    def _stop_process(self):
        if self.process and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait()
        self.process = None
        if self.handle:
            self.handle.close()
            self.handle = None

    def start(self):
        self._stop_process()
        if self.binary is None:
            self.binary = ensure_cloudflared(self.scratch)
        self.output.mkdir(parents=True, exist_ok=True)
        self.handle = self.log_path.open('w')
        cmd = [
            str(self.binary), 'tunnel', '--no-autoupdate',
            '--protocol', 'http2', '--url', self.target_url,
        ]
        self.process = subprocess.Popen(
            cmd, stdout=self.handle, stderr=subprocess.STDOUT, start_new_session=True,
        )
        deadline = time.monotonic() + self.startup_timeout
        found_url = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                tail = self.log_path.read_text(errors='replace')[-2000:]
                raise RuntimeError(f'cloudflared exited ({self.process.returncode}):\n{tail}')
            text = self.log_path.read_text(errors='replace')
            match = TRYCLOUDFLARE_RE.search(text)
            if match:
                found_url = match.group(0)
                break
            time.sleep(1)
        if not found_url:
            self._stop_process()
            tail = self.log_path.read_text(errors='replace')[-2000:]
            raise TimeoutError(f'cloudflared did not publish a URL within {self.startup_timeout}s:\n{tail}')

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
            time.sleep(2)
        self.url = found_url
        event('tunnel_ready', url=found_url, base_url=found_url + '/v1', health_verified=verified)
        return found_url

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
        self._stop_process()
