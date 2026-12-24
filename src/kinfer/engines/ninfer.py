"""NInfer v3 (Qwen4ExpForCausalLM) SM75 builder and managed dual-T4 multimodal server."""
from .. import __version__
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

from ..common import DEFAULT_SERVED_MODEL_NAME, command, config_path, enforce_sm75_kv, event, sha256_file, write_json
from .base import BaseServer, checkout, cuda_driver_options, download_hf_file, import_runtime_archive, safe_extract_tar


ALLOWED_KV = ('fp16', 'int8', 'k8v4', 'rk8v4', 'rk4v4', 'rk4v4-e8')


def _validate_zstd_tar_members(archive_path):
    """Inspect a .tar.zst archive in one pass before extraction and reject unsafe entries."""
    res = subprocess.run(
        ['tar', '--zstd', '-tvf', str(archive_path)],
        capture_output=True, text=True, timeout=180,
    )
    if res.returncode != 0:
        raise RuntimeError(f'Failed to inspect zstd archive: {(res.stdout + res.stderr)[-600:]}')
    for raw_line in res.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line[0] not in ('-', 'd'):
            raise RuntimeError(f'Rejected unsafe tar member in {archive_path.name}: {line}')
        parts = line.split(None, 5)
        if len(parts) < 6:
            raise RuntimeError(f'Unparseable tar listing entry in {archive_path.name}: {line}')
        member_name = parts[5]
        if not member_name or member_name.startswith(('/', '\\')) or '\x00' in member_name:
            raise RuntimeError(f'Rejected absolute tar member in {archive_path.name}: {member_name}')
        rel = Path(member_name.replace('\\', '/'))
        if rel.is_absolute() or '..' in rel.parts:
            raise RuntimeError(f'Rejected path traversal tar member in {archive_path.name}: {member_name}')


def _try_prebuilt_archive(prebuilt, source_meta, mode_label, install_subdir, scratch, output):
    if not prebuilt or not prebuilt.get('url'):
        return None
    install_dir = Path(scratch) / install_subdir
    install_dir.mkdir(parents=True, exist_ok=True)
    archive = install_dir / 'ninfer-prebuilt.tar.gz'
    try:
        if not archive.exists() or sha256_file(archive) != prebuilt['sha256']:
            event('prebuilt_download_start', engine='ninfer', mode=mode_label, tag=prebuilt['tag'])
            fd, tmp_name = tempfile.mkstemp(prefix='ninfer-prebuilt-', suffix='.part', dir=str(install_dir))
            part = Path(tmp_name)
            try:
                req = urllib.request.Request(prebuilt['url'], headers={'User-Agent': f'kinfer/{__version__}'})
                with os.fdopen(fd, 'wb') as dst:
                    fd = -1
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        shutil.copyfileobj(resp, dst, length=8 * 1024 * 1024)
                digest = sha256_file(part)
                if digest != prebuilt['sha256']:
                    raise RuntimeError(f'Prebuilt NInfer SHA-256 mismatch: {digest}')
                part.replace(archive)
            except BaseException:
                if fd >= 0:
                    os.close(fd)
                part.unlink(missing_ok=True)
                raise
            event('prebuilt_download_complete', engine='ninfer', mode=mode_label, bytes=archive.stat().st_size)
        extracted = install_dir / 'extracted'
        if not extracted.exists():
            staging = Path(tempfile.mkdtemp(prefix='extracted-', dir=str(install_dir)))
            try:
                if '.tar.zst' in str(prebuilt['url']):
                    if not shutil.which('zstd') and Path('/kaggle/working').exists() and hasattr(os, 'geteuid') and os.geteuid() == 0:
                        command(['apt-get', 'update', '-qq'], Path(output) / f'{install_subdir}.log', timeout=180)
                        command(['apt-get', 'install', '-y', '--no-install-recommends', 'zstd'],
                                Path(output) / f'{install_subdir}.log', timeout=180)
                    _validate_zstd_tar_members(archive)
                    command(['tar', '--zstd', '-xf', str(archive), '-C', str(staging)],
                            Path(output) / f'{install_subdir}.log', timeout=300)
                    staging_resolved = staging.resolve()
                    for item in staging.rglob('*'):
                        if item.is_symlink() or (item.is_file() and staging_resolved not in item.resolve().parents):
                            raise RuntimeError(f'Unexpected archive member in {archive.name}: {item}')
                else:
                    safe_extract_tar(archive, staging, label=archive.name)
                staging.replace(extracted)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        candidates = sorted(extracted.rglob('ninfer-serve'))
        if not candidates:
            raise RuntimeError('ninfer-serve binary not found inside prebuilt archive')
        binary = candidates[0]
        binary_sha = sha256_file(binary)
        if prebuilt.get('binary_sha256') and binary_sha != prebuilt['binary_sha256']:
            raise RuntimeError(f'Extracted ninfer-serve SHA-256 mismatch: {binary_sha}')
        env = dict(os.environ)
        bin_dir = str(binary.parent.resolve())
        existing_ld = env.get('LD_LIBRARY_PATH', '')
        env['LD_LIBRARY_PATH'] = f'{bin_dir}:{existing_ld}' if existing_ld else bin_dir
        probe = subprocess.run([str(binary), '--version'], capture_output=True, text=True, env=env, timeout=60)
        if probe.returncode != 0:
            raise RuntimeError(f'Prebuilt ninfer-serve incompatible ({probe.returncode}): '
                               + (probe.stdout + probe.stderr)[-600:])
        write_json(Path(output) / 'runtime-ninfer.json', {
            'source': source_meta, 'mode': mode_label, 'cuda_architecture': 75,
            'binary_sha256': binary_sha, 'version': probe.stdout + probe.stderr,
        })
        event('prebuilt_ready', engine='ninfer', mode=mode_label, binary=str(binary),
              version=(probe.stdout + probe.stderr).strip()[:120])
        return binary
    except Exception as exc:
        event('prebuilt_unavailable', engine='ninfer', mode=mode_label, reason=str(exc)[:600])
        return None


def _try_prebuilt_ninfer(spec, scratch, output):
    return _try_prebuilt_archive(
        spec.get('prebuilt'), spec, 'official_prebuilt', 'runtime-ninfer-prebuilt', scratch, output,
    )


def _ensure_ninfer_system_deps(source, log):
    needed_bins = ('pkg-config', 'nasm', 'meson', 'ninja', 'make')
    has_zlib = bool(shutil.which('pkg-config')) and subprocess.run(
        ['pkg-config', '--exists', 'zlib']).returncode == 0
    if not (all(shutil.which(b) for b in needed_bins) and has_zlib):
        if Path('/kaggle/working').exists() and hasattr(os, 'geteuid') and os.geteuid() == 0:
            event('build_stage', engine='ninfer', stage='apt_install_deps')
            command(['apt-get', 'update', '-qq'], log, timeout=300)
            command(['apt-get', 'install', '-y', '--no-install-recommends',
                     'pkg-config', 'zlib1g-dev', 'nasm', 'meson', 'ninja-build',
                     'make', 'bzip2', 'xz-utils'], log, timeout=600)
    missing = [b for b in needed_bins if not shutil.which(b)]
    if missing:
        raise RuntimeError(f'NInfer build tools missing: {missing}')
    event('build_stage', engine='ninfer', stage='fetch_media_sources')
    command(['bash', str(Path(source) / 'scripts/fetch-media-sources.sh')],
            log, timeout=600, cwd=source)


def build_ninfer(protocol, scratch, output, export=False, patch_file=None, source_revision=None,
                 build_sm75_fork=False, root=None):
    spec = dict(protocol['runtime_pins']['ninfer'])
    fork = spec.get('sm75_fork') or {}
    if build_sm75_fork and not patch_file and fork.get('patch'):
        patch_file = config_path(fork['patch'], root)
        source_revision = source_revision or fork.get('revision')
    if source_revision:
        spec['revision'] = source_revision
    scratch, output = Path(scratch), Path(output)
    if not patch_file:
        accepted = []
        if fork.get('revision'):
            accepted.append(fork['revision'])
        if spec.get('revision') not in accepted:
            accepted.append(spec['revision'])
        try:
            imported = import_runtime_archive(
                'ninfer', 'ninfer-runtime-artifact.json', 'ninfer-runtime.tar.gz',
                'runtime-ninfer/build/apps/ninfer-serve', spec, scratch, output,
                accepted_revisions=accepted, dataset=protocol.get('serve_dataset'),
            )
        except RuntimeError as exc:
            event('dataset_runtime_skipped', engine='ninfer', reason=str(exc))
            imported = None
        if imported is not None:
            return imported
        fork_prebuilt = _try_prebuilt_archive(
            fork.get('prebuilt'), {**spec, 'revision': fork.get('revision', spec.get('revision'))},
            'sm75_fork_prebuilt', 'runtime-ninfer-sm75-fork', scratch, output,
        )
        if fork_prebuilt is not None:
            return fork_prebuilt
        prebuilt = _try_prebuilt_ninfer(spec, scratch, output)
        if prebuilt is not None:
            return prebuilt
    source = scratch / 'runtime-ninfer'
    binary = source / 'build/apps/ninfer-serve'
    if not binary.exists():
        log = output / 'build-ninfer.log'
        event('build_start', engine='ninfer', revision=spec['revision'], patch=str(patch_file) if patch_file else None)
        checkout(spec, source, log)
        if patch_file:
            patch_path = Path(patch_file).resolve()
            event('build_stage', engine='ninfer', stage='apply_patch', patch=patch_path.name)
            command(['git', 'apply', '--verbose', str(patch_path)], log, timeout=120, cwd=source)
        _ensure_ninfer_system_deps(source, log)
        event('build_stage', engine='ninfer', stage='configure')
        command([
            'cmake', '-S', source, '-B', source / 'build', '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release',
            '-DCMAKE_CUDA_ARCHITECTURES=75',
            '-DNINFER_BUILD_APPS=ON',
            '-DNINFER_BUILD_BENCHMARKS=OFF',
            '-DBUILD_TESTING=OFF',
            *cuda_driver_options(),
        ], log, timeout=300)
        jobs = str(min(4, os.cpu_count() or 2))
        event('build_stage', engine='ninfer', stage='compile', jobs=jobs)
        command(['cmake', '--build', source / 'build', '--target', 'ninfer-serve', '-j', jobs],
                log, timeout=25200, progress='build_progress')
        event('build_complete', engine='ninfer', binary_sha256=sha256_file(binary))
    version = subprocess.run([binary, '--version'], capture_output=True, text=True, timeout=60)
    write_json(output / 'runtime-ninfer.json', {
        'source': spec, 'mode': 'source_build', 'cuda_architecture': 75,
        'binary_sha256': sha256_file(binary), 'version': version.stdout + version.stderr,
    })
    if export:
        export_ninfer_runtime(binary, spec, scratch, output)
    return binary


def export_ninfer_runtime(binary, spec, scratch, output):
    libs = subprocess.check_output(['ldd', binary], text=True, timeout=30)
    if 'not found' in libs:
        raise RuntimeError('Built ninfer-serve has unresolved shared library dependencies')
    archive_path = Path(output) / 'ninfer-runtime.tar.gz'
    with tarfile.open(archive_path, 'w:gz', compresslevel=1, dereference=True) as archive:
        archive.add(binary, arcname='runtime-ninfer/build/apps/ninfer-serve')
        for lib in sorted((Path(scratch) / 'runtime-ninfer/build').rglob('*.so*')):
            if lib.is_file():
                archive.add(lib, arcname=str(lib.relative_to(scratch)))
    write_json(Path(output) / 'ninfer-runtime-artifact.json', {
        'status': 'compiled_and_exported',
        'source': spec,
        'cuda_architecture': 75,
        'binary_sha256': sha256_file(binary),
        'archive_sha256': sha256_file(archive_path),
    })
    event('runtime_exported', engine='ninfer', bytes=archive_path.stat().st_size)


def attach_dflash2_q8_0(model_path, dflash2_spec, ninfer_repo_spec, scratch, output):
    """Download DFlash2 safetensors and append Q8_0 projections to a NInfer v3 artifact."""
    model_path = Path(model_path)
    scratch, output = Path(scratch), Path(output)
    repo_slug = dflash2_spec['repo'].split('/')[0].lower()
    suffix = '' if repo_slug == 'radixark' else f'-{repo_slug}'
    attached = scratch / 'models-dflash2' / f'{model_path.stem}-dflash2{suffix}-q8_0.ninfer'
    if attached.exists():
        event('dflash2_attach_cached', path=str(attached), bytes=attached.stat().st_size)
        return attached

    cache = scratch / 'models'
    weights_path, weights_sha, _ = download_hf_file(
        dflash2_spec['repo'], dflash2_spec['revision'], dflash2_spec['weights_file'],
        dflash2_spec.get('weights_size'), dflash2_spec.get('weights_sha256'), cache,
    )
    config_path, config_sha, _ = download_hf_file(
        dflash2_spec['repo'], dflash2_spec['revision'], dflash2_spec['config_file'],
        dflash2_spec.get('config_size'), None, cache,
    )
    tools_repo = scratch / 'ninfer-tools-src'
    log = output / 'attach-dflash2.log'
    if not (tools_repo / 'scripts/pods/attach_dflash2.py').exists():
        checkout(ninfer_repo_spec, tools_repo, log)

    attached.parent.mkdir(parents=True, exist_ok=True)
    event('dflash2_attach_start', base=model_path.name, drafter=dflash2_spec['repo'])
    command([
        sys.executable, '-m', 'scripts.pods.attach_dflash2',
        '--base', str(model_path),
        '--safetensors', str(weights_path),
        '--config', str(config_path),
        '--matrix-format', 'q8_0',
        '--source', f"repo={dflash2_spec['repo']}",
        '--source', f"revision={dflash2_spec['revision']}",
        '--output', str(attached),
    ], log, timeout=1800, cwd=tools_repo, progress='dflash2_attach_progress')

    write_json(output / 'dflash2-attachment.json', {
        'base_model': str(model_path),
        'attached_model': str(attached),
        'bytes': attached.stat().st_size,
        'drafter_repo': dflash2_spec['repo'],
        'drafter_revision': dflash2_spec['revision'],
        'weights_sha256': weights_sha,
        'config_sha256': config_sha,
        'matrix_format': 'q8_0',
    })
    event('dflash2_attach_complete', path=str(attached), bytes=attached.stat().st_size)
    return attached


class NinferServer(BaseServer):
    """Dual-T4 ninfer-serve for Qwen4-35B-A3B with RAM-resident Engram and overlay/resident Vision."""

    def __init__(self, binary, bundle, profile, protocol, output):
        super().__init__('ninfer', binary, bundle, profile, protocol, output)
        kv = profile.get('kv', 'fp16')
        enforce_sm75_kv(kv)
        if kv not in ALLOWED_KV:
            raise ValueError(f'Unsupported NInfer SM75 KV dtype: {kv}')
        split = profile.get('split', 'layer')
        if split not in ('layer', 'tensor'):
            raise ValueError(f'Unsupported NInfer split mode: {split}')
        host = str(profile.get('host', '127.0.0.1'))
        port = int(profile.get('port', 8080)) or 8080
        args = [
            str(self.binary),
            str(bundle['model']),
            '--model-id', str(profile.get('served_model_name', DEFAULT_SERVED_MODEL_NAME)),
            '--host', host,
            '--port', str(port),
            '--devices', '0,1',
            '--ngram-table', str(bundle['engram']),
            '--ngram-residency', profile.get('ngram_residency', 'ram'),
            '--max-context', str(self.context_tokens),
            '--kv-capacity', str(self.context_tokens),
            '--kv-dtype', kv,
            '--max-concurrency', '1',
        ]
        probe_host = '127.0.0.1' if host in ('0.0.0.0', '::', '') else host
        self.base = f'http://{probe_host}:{port}'
        if profile.get('ubatch'):
            args += ['--prefill-chunk', str(profile['ubatch'])]
        if profile.get('kv_resident'):
            args += ['--kv-resident', str(profile['kv_resident'])]
        if split == 'tensor':
            args += ['--tensor-parallel']
            tensor_split = profile.get('tensor_split')
            if tensor_split and str(tensor_split).lower() != 'auto':
                args += ['--tensor-split', str(tensor_split)]
            if profile.get('tp_transport'):
                args += ['--tensor-parallel-transport', str(profile['tp_transport'])]
            if profile.get('tp_prompt_partials'):
                args += ['--tensor-parallel-prompt-partials', str(profile['tp_prompt_partials'])]
            if profile.get('tensor_attention'):
                args += ['--tensor-attention', str(profile['tensor_attention'])]
            if profile.get('expert_placement'):
                args += ['--expert-placement', str(profile['expert_placement'])]
        elif profile.get('stage_layers'):
            args += ['--stage-layers', str(profile['stage_layers'])]
        if profile.get('gpu_clock_floor'):
            args += ['--gpu-clock-floor', str(profile['gpu_clock_floor'])]
        if profile.get('api_key'):
            args += ['--api-key', str(profile['api_key'])]
        if profile.get('cors'):
            args += ['--cors']
        if not profile.get('prefix_reuse', False):
            args += ['--no-prefix-reuse']
        if profile.get('vision', True):
            residency = profile.get('vision_residency', 'overlay')
            if residency not in ('overlay', 'resident', 'cpu'):
                raise ValueError(f'Unsupported NInfer vision residency: {residency}')
            args += ['--vision', '--vision-residency', residency]
        spec_mode = profile.get('spec_type', 'mtp')
        draft = int(profile.get('draft', 0))
        if spec_mode == 'auto':
            pass
        elif draft > 0:
            args += ['--spec', spec_mode, '--draft-tokens', str(draft)]
            if 'draft_min_p' in profile:
                args += ['--draft-min-p', str(profile['draft_min_p'])]
            if profile.get('full_draft_head'):
                args += ['--full-draft-head']
            if profile.get('lm_head_draft'):
                args += ['--lm-head-draft']
            if profile.get('lookup_ngram'):
                args += ['--lookup-ngram', str(profile['lookup_ngram']),
                         '--lookup-draft-tokens', str(profile.get('lookup_draft_tokens', 7))]
        else:
            args += ['--spec', 'none']
        if profile.get('extra_args'):
            args += [str(x) for x in profile['extra_args']]
        self.args = args

    def validate_loaded_state(self):
        super().validate_loaded_state()
        settings = self.props.get('default_generation_settings', {})
        draft = int(self.profile.get('draft', 0))
        spec_mode = self.profile.get('spec_type', 'mtp')
        if draft > 0 and settings.get('speculative') is False:
            raise RuntimeError(f'ninfer-serve disabled speculative decoding despite --spec {spec_mode}')
        if draft == 0 and settings.get('speculative') is True:
            raise RuntimeError('ninfer-serve left speculative decoding enabled despite --spec none')
