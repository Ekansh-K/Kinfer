"""Shared hardware checks, artifact verification, and managed server lifecycle."""
import glob
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time

from ..common import (
    command,
    enforce_context,
    event,
    popen_session_kwargs,
    read_json,
    redact_args,
    request_json,
    sha256_file,
    terminate_process,
    write_json,
)
from ..processes import OwnedProcesses
from ..telemetry import TelemetrySampler, Trace, read_host_memory


def probe_peer_access(library):
    source = (
        'import ctypes,json,sys\n'
        'rt=ctypes.CDLL(sys.argv[1]); out={}\n'
        'for a,b in ((0,1),(1,0)):\n'
        '    ok=ctypes.c_int()\n'
        '    code=rt.cudaDeviceCanAccessPeer(ctypes.byref(ok),a,b)\n'
        '    out[f"{a}_{b}"]={"code":code,"accessible":bool(ok.value) if code==0 else None}\n'
        'print(json.dumps(out))\n'
    )
    result = subprocess.run([sys.executable, '-c', source, str(library)],
                            capture_output=True, text=True, timeout=30)
    return {
        'code': result.returncode,
        'directions': json.loads(result.stdout) if result.returncode == 0 else None,
        'error': result.stderr if result.returncode else None,
    }


def environment(output, require_dual_t4=True):
    report = {'python': sys.version, 'host_memory': read_host_memory(), 'commands': {}}
    if Path('/etc/os-release').exists():
        report['os_release'] = Path('/etc/os-release').read_text()
    report['nsys'] = shutil.which('nsys')
    for name, args in {
        'gpu': ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
        'topology': ['nvidia-smi', 'topo', '-m'],
        'cuda': ['nvcc', '--version'],
        'disk': ['df', '-h', '/tmp', '/kaggle/working'],
    }.items():
        r = subprocess.run(args, capture_output=True, text=True, timeout=30)
        report['commands'][name] = {'code': r.returncode, 'output': r.stdout + r.stderr}
    gpu_lines = [line for line in report['commands']['gpu']['output'].strip().splitlines() if line.strip()]
    if require_dual_t4 and (len(gpu_lines) != 2 or any('T4' not in x for x in gpu_lines)):
        raise RuntimeError(f'Kinfer v2 requires two T4 GPUs; observed: {gpu_lines}')
    try:
        library = 'libcudart.so.12'
        try:
            dist = importlib.metadata.distribution('nvidia-cuda-runtime-cu12')
            hits = [Path(dist.locate_file(p)).resolve() for p in (dist.files or [])
                    if Path(p).name == library and Path(dist.locate_file(p)).is_file()]
            if len(hits) == 1:
                library = str(hits[0])
        except importlib.metadata.PackageNotFoundError:
            pass
        report['cuda_peer_probe'] = {'library': library, **probe_peer_access(library)}
    except (OSError, subprocess.SubprocessError) as exc:
        report['cuda_peer_probe'] = {'error': str(exc)}
    write_json(Path(output) / 'environment.json', report)
    return report


def checkout(spec, path, log):
    path = Path(path)
    if not (path / '.git').exists():
        path.mkdir(parents=True, exist_ok=True)
        command(['git', 'init', path], log)
        command(['git', '-C', path, 'remote', 'add', 'origin',
                 f"https://github.com/{spec['repo']}.git"], log)
    command(['git', '-C', path, 'fetch', '--progress', '--depth', '1', 'origin', spec['revision']],
            log, progress='source_fetch_progress')
    command(['git', '-C', path, 'checkout', '--detach', spec['revision']], log)


def cuda_driver_options():
    """Kaggle images provide libcuda.so.1 without the unversioned libcuda.so symlink."""
    candidates = (
        glob.glob('/usr/lib/*/libcuda.so.1')
        + glob.glob('/usr/lib64-nvidia/libcuda.so.1')
        + glob.glob('/usr/local/nvidia/lib64/libcuda.so.1')
    )
    return next(([f'-DCUDA_cuda_driver_LIBRARY={p}'] for p in candidates if Path(p).exists()), [])


def download_hf_file(repo, revision, filename, expected_size, expected_sha256, cache_dir):
    from huggingface_hub import hf_hub_download
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if expected_size and shutil.disk_usage(cache_dir).free < expected_size + 2 * 1024**3:
        raise RuntimeError(f'Insufficient free disk in {cache_dir} for {filename}')
    event('download_start', repo=repo, file=filename, expected_bytes=expected_size)
    path = None
    last_exc = None
    for attempt in range(1, 5):
        try:
            path = Path(hf_hub_download(repo, filename, revision=revision, cache_dir=str(cache_dir)))
            break
        except Exception as exc:
            last_exc = exc
            if attempt >= 4:
                raise
            os.environ['HF_HUB_DISABLE_XET'] = '1'
            wait_s = 15 * attempt
            event('download_retry', repo=repo, file=filename, attempt=attempt, wait_s=wait_s, error=str(exc)[:300])
            time.sleep(wait_s)
    if path is None:
        raise last_exc
    actual_size = path.stat().st_size
    if expected_size and actual_size != expected_size:
        raise RuntimeError(f'Size mismatch for {filename}: got {actual_size}, expected {expected_size}')
    digest = sha256_file(path)
    if expected_sha256 and digest != expected_sha256:
        raise RuntimeError(f'SHA-256 mismatch for {filename}: got {digest}, expected {expected_sha256}')
    event('download_complete', repo=repo, file=filename, bytes=actual_size, sha256=digest)
    return path, digest, actual_size


def download_model_bundle(spec, scratch, output):
    """Download and verify Qwen4-35B-A3B core weights, IQ4_NL Engram, and optional mmproj."""
    cache = Path(scratch) / 'models'
    manifest = {'engine': spec['engine'], 'files': {}}
    model_path, model_sha, model_bytes = download_hf_file(
        spec['repo'], spec['revision'], spec['model']['file'],
        spec['model'].get('size'), spec['model'].get('sha256'), cache,
    )
    manifest['files']['model'] = {'path': str(model_path), 'bytes': model_bytes, 'sha256': model_sha}
    engram_spec = spec['engram']
    engram_repo = engram_spec.get('repo', spec['repo'])
    engram_rev = engram_spec.get('revision', spec['revision'])
    engram_path, engram_sha, engram_bytes = download_hf_file(
        engram_repo, engram_rev, engram_spec['file'],
        engram_spec.get('size'), engram_spec.get('sha256'), cache,
    )
    manifest['files']['engram'] = {'path': str(engram_path), 'bytes': engram_bytes, 'sha256': engram_sha}
    mmproj_path = None
    if 'mmproj' in spec:
        mm_spec = spec['mmproj']
        mm_repo = mm_spec.get('repo', spec['repo'])
        mm_rev = mm_spec.get('revision', spec['revision'])
        mmproj_path, mm_sha, mm_bytes = download_hf_file(
            mm_repo, mm_rev, mm_spec['file'],
            mm_spec.get('size'), mm_spec.get('sha256'), cache,
        )
        manifest['files']['mmproj'] = {'path': str(mmproj_path), 'bytes': mm_bytes, 'sha256': mm_sha}
    write_json(Path(output) / 'model-manifest.json', manifest)
    return {'model': model_path, 'engram': engram_path, 'mmproj': mmproj_path, 'manifest': manifest}


def safe_extract_tar(archive_file, staged_dir, label=None):
    """Single-pass streaming tar extraction that validates every member before writing."""
    archive_label = label or Path(archive_file).name
    staged_dir = Path(staged_dir)
    staged_dir.mkdir(parents=True, exist_ok=True)
    staged_resolved = staged_dir.resolve()
    with tarfile.open(archive_file, 'r:*') as archive:
        for member in archive:
            name = member.name
            if not name or '\x00' in name or name.startswith(('/', '\\')):
                raise RuntimeError(f'Unexpected archive member in {archive_label}: {name}')
            rel = Path(name.replace('\\', '/'))
            if rel.is_absolute() or '..' in rel.parts:
                raise RuntimeError(f'Unexpected archive member in {archive_label}: {name}')
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise RuntimeError(f'Unexpected archive member in {archive_label}: {name}')
            if not (member.isfile() or member.isdir()):
                raise RuntimeError(f'Unexpected archive member in {archive_label}: {name}')
            dest = (staged_dir / rel).resolve()
            if dest != staged_resolved and staged_resolved not in dest.parents:
                raise RuntimeError(f'Unexpected archive member in {archive_label}: {name}')
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = archive.extractfile(member)
            if src is None:
                raise RuntimeError(f'Unable to extract archive member in {archive_label}: {member.name}')
            with src, dest.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            if os.name != 'nt':
                dest.chmod(member.mode & 0o777)


def import_runtime_archive(engine, manifest_name, archive_name, binary_relpath, expected_source, scratch, output,
                           inputs=Path('/kaggle/input'), accepted_revisions=None, dataset=None):
    """Import a pre-built SM75 binary archive from attached Kaggle inputs if pinned revision matches."""
    if not inputs.exists():
        return None
    wanted_revs = list(accepted_revisions) if accepted_revisions else [expected_source.get('revision')]
    wanted_repo = expected_source.get('repo')
    matches = []
    for path in sorted(inputs.rglob(manifest_name)):
        meta = read_json(path)
        src = meta.get('source') or {}
        rev = src.get('revision')
        if (meta.get('status') == 'compiled_and_exported'
                and meta.get('cuda_architecture') == 75
                and (not wanted_repo or src.get('repo') == wanted_repo)
                and rev in wanted_revs):
            matches.append((wanted_revs.index(rev), path, meta))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    _, manifest_path, meta = matches[0]
    archive_path = manifest_path.with_name(archive_name)
    if not archive_path.exists():
        archive_path = manifest_path.with_name(archive_name + '.bin')
    if not archive_path.exists():
        return None
    # Public datasets must match the release pinned by the package itself.
    mount = archive_path.relative_to(inputs).parts[0]
    if expected_source.get('sm75_fork') and (mount == 'datasets' or (dataset and mount == dataset.split('/')[1])):
        release = expected_source['sm75_fork']['prebuilt']
        if meta['archive_sha256'] != release['sha256'] or meta['binary_sha256'] != release['binary_sha256']:
            raise RuntimeError('Mounted runtime does not match the pinned SM75 release')
    if sha256_file(archive_path) != meta['archive_sha256']:
        raise RuntimeError(f'Imported {engine} runtime archive SHA-256 mismatch')
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        staged = Path(tmp)
        safe_extract_tar(archive_path, staged, label=archive_name)
        candidate = staged / binary_relpath
        if not candidate.is_file() or sha256_file(candidate) != meta['binary_sha256']:
            raise RuntimeError(f'Imported {engine} binary SHA-256 mismatch')
        for item in staged.rglob('*'):
            if item.is_file():
                target = scratch / item.relative_to(staged)
                target.parent.mkdir(parents=True, exist_ok=True)
                item.replace(target)
    binary = scratch / binary_relpath
    write_json(Path(output) / f'{engine}-runtime-import.json', meta)
    event('runtime_imported', engine=engine, binary_sha256=meta['binary_sha256'])
    return binary


class BaseServer:
    """Managed HTTP inference server with dynamic port, telemetry, and guaranteed teardown."""

    startup_timeout = 900

    def __init__(self, engine, binary, bundle, profile, protocol, output):
        self.engine = engine
        self.binary = Path(binary)
        self.bundle = bundle
        self.profile = dict(profile)
        self.protocol = protocol
        self.output = Path(output)
        self.context_tokens = int(profile.get('context_tokens', protocol['context_tokens']))
        enforce_context(self.context_tokens)
        self.base = 'http://127.0.0.1:8080'
        self.args = []
        self.props = {}
        self.log = self.output / f"{profile['id']}.server.log"
        self.handle = None
        self.process = None
        self.on_started = None
        self.owned_processes = None
        self.telemetry = TelemetrySampler(self.output / f"{profile['id']}.telemetry.jsonl")
        self.trace = Trace(
            self.output,
            enabled=bool(profile.get('trace', False)),
            window=profile.get('trace_window', 'decode'),
            seconds=profile.get('trace_seconds', 5),
            graph=profile.get('trace_graph', 'node'),
            labels=profile.get('trace_labels'),
        )

    def build_env(self):
        env = dict(os.environ)
        env['CUDA_VISIBLE_DEVICES'] = '0,1'
        bin_dir = str(self.binary.parent.resolve())
        existing = env.get('LD_LIBRARY_PATH', '')
        env['LD_LIBRARY_PATH'] = f'{bin_dir}:{existing}' if existing else bin_dir
        for k, v in (self.profile.get('env') or {}).items():
            env[str(k)] = str(v)
        return env

    def _rebind_port(self):
        if '--port' not in self.args:
            return
        requested = self.profile.get('port')
        if requested and int(requested) > 0:
            port = int(requested)
        else:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
        self.args[self.args.index('--port') + 1] = str(port)
        probe_host = self.profile.get('host', '127.0.0.1')
        if probe_host in ('0.0.0.0', '::', ''):
            probe_host = '127.0.0.1'
        self.base = f'http://{probe_host}:{port}'

    def auth_headers(self):
        key = self.profile.get('api_key')
        return {'Authorization': f'Bearer {key}'} if key else {}

    def __enter__(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self._rebind_port()
        env = self.build_env()
        self.handle = self.log.open('w')
        safe_profile = {k: ('***' if k == 'api_key' and v else v) for k, v in self.profile.items()}
        write_json(self.output / f"{self.profile['id']}.launch.json", {
            'engine': self.engine, 'profile': safe_profile, 'args': redact_args(self.args),
            'context_tokens': self.context_tokens,
        })
        self.telemetry.start()
        try:
            self.process = subprocess.Popen(
                self.trace.launch(self.args),
                stdout=self.handle, stderr=subprocess.STDOUT,
                env=env, **popen_session_kwargs(),
            )
            self.owned_processes = OwnedProcesses(self.process.pid)
            self.telemetry.attach(self.process.pid)
            event('server_started', engine=self.engine, profile=self.profile['id'],
                  pid=self.process.pid, context=self.context_tokens)
            if self.on_started:
                self.on_started(self.base)
            deadline = time.monotonic() + self.startup_timeout
            headers = self.auth_headers()
            while time.monotonic() < deadline:
                self.owned_processes.refresh()
                if self.process.poll() is not None:
                    tail = self.log.read_text(errors='replace')[-9000:]
                    raise RuntimeError(f"{self.engine} exited at startup ({self.process.returncode}):\n{tail}")
                try:
                    if request_json(self.base + '/health', timeout=2).get('status') == 'ok':
                        self.props = request_json(self.base + '/props', timeout=10, headers=headers)
                        self.validate_loaded_state()
                        event('server_ready', engine=self.engine, profile=self.profile['id'])
                        return self
                except (OSError, TimeoutError):
                    pass
                time.sleep(0.5)
            tail = self.log.read_text(errors='replace')[-5000:]
            raise TimeoutError(f'{self.engine} did not become healthy within {self.startup_timeout}s:\n{tail}')
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def validate_loaded_state(self):
        settings = self.props.get('default_generation_settings', {})
        actual_ctx = settings.get('n_ctx') or self.props.get('n_ctx')
        if actual_ctx is not None and actual_ctx < self.context_tokens:
            raise RuntimeError(f'{self.engine} reduced context from {self.context_tokens} to {actual_ctx}')

    def tokenize(self, text):
        return request_json(self.base + '/tokenize', {'content': text, 'add_special': False})['tokens']

    def detokenize(self, tokens):
        return request_json(self.base + '/detokenize', {'tokens': tokens})['content']

    def __exit__(self, *_):
        try:
            self.trace.close()
        finally:
            if self.process and self.process.poll() is None:
                if self.owned_processes:
                    self.owned_processes.kill(signal.SIGTERM)
                terminate_process(self.process, force=False)
                try:
                    self.process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if self.owned_processes:
                        self.owned_processes.kill(getattr(signal, 'SIGKILL', signal.SIGTERM))
                    terminate_process(self.process, force=True)
                    self.process.wait(timeout=10)
            self.telemetry.stop()
            write_json(self.output / f"{self.profile['id']}.telemetry-summary.json",
                       self.telemetry.summary())
            if self.handle:
                self.handle.close()
                self.handle = None
