"""Create private, self-contained Kaggle scripts from Kinfer v2 source (no credentials)."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

from .common import DEFAULT_SERVED_MODEL_NAME, PACKAGE_DIR, config_dir, config_path, enforce_context, read_json, write_json
from .serve import PRESETS


def _zip_kinfer_source(root=None, job_override=None):
    buf = io.BytesIO()
    cfg_root = config_dir(root)
    pkg_root = PACKAGE_DIR
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(pkg_root.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts:
                continue
            rel_in_pkg = path.relative_to(pkg_root)
            if rel_in_pkg.parts and rel_in_pkg.parts[0] == 'configs':
                continue
            archive.write(path, (Path('src/kinfer') / rel_in_pkg).as_posix())
        for path in sorted(cfg_root.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts:
                continue
            rel_in_cfg = path.relative_to(cfg_root)
            arc_rel = Path('src/kinfer/configs') / rel_in_cfg
            if job_override is not None and rel_in_cfg == Path('jobs.json'):
                job_id, job = job_override
                info = zipfile.ZipInfo.from_file(path, arc_rel.as_posix())
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, json.dumps({job_id: job}, indent=2) + '\n')
            else:
                archive.write(path, arc_rel.as_posix())
    payload = buf.getvalue()
    return payload, base64.b64encode(payload).decode('ascii'), hashlib.sha256(payload).hexdigest()


def package_serve(root, account, owner, slug, title, destination, preset='quality', context=65536,
                  served_model_name=DEFAULT_SERVED_MODEL_NAME, api_key='', max_hours=8.5, qsa_top_blocks=None,
                  extra_serve_args=None, kernel_sources=None, build_sm75_fork=False):
    """Package a private Kaggle dual-T4 serving kernel running kinfer.serve --tunnel."""
    destination = Path(destination)
    enforce_context(context)
    protocol = read_json(config_path('protocol.json', root))
    models = read_json(config_path('models.json', root))
    base = PRESETS[preset]
    spec = models[base['model']]
    needs_dflash2 = bool(not spec.get('dflash2_bundled') and spec.get('dflash2_source'))

    _, encoded, digest = _zip_kinfer_source(root)
    serve_argv = [
        'kinfer.serve',
        '--root', '/tmp/kinfer-source',
        '--preset', preset,
        '--context', str(context),
        '--served-model-name', served_model_name,
        '--host', '127.0.0.1',
        '--port', '8080',
        '--tunnel',
        '--cors',
        '--max-hours', str(max_hours),
        '--scratch', '/tmp/kinfer-serve',
        '--output', '/kaggle/working/kinfer-serve-out',
    ]
    if qsa_top_blocks is not None:
        serve_argv += ['--qsa-top-blocks', str(int(qsa_top_blocks))]
    if build_sm75_fork:
        serve_argv += ['--build-sm75-fork']
    if extra_serve_args:
        serve_argv += list(extra_serve_args)

    packages = [f"{name}=={version}" for name, version in protocol['packages'].items()
                if name != 'evalplus']
    if needs_dflash2:
        packages += ['safetensors', 'gguf']

    destination.mkdir(parents=True, exist_ok=True)
    script = f'''# Generated Kinfer v2 private Kaggle serving script.
import base64, hashlib, io, json, os, pathlib, subprocess, sys, zipfile
payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}
root = pathlib.Path('/tmp/kinfer-source')
root.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(payload)).extractall(root)
output = pathlib.Path('/kaggle/working/kinfer-serve-out')
output.mkdir(parents=True, exist_ok=True)
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['KINFER_API_KEY'] = {api_key!r}
print(json.dumps({{'event': 'serve_install_start', 'preset': {preset!r}, 'context': {context!r}}}), flush=True)
with (output / 'installation.log').open('w') as log:
    res = subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', *{packages!r}],
                         stdout=log, stderr=subprocess.STDOUT)
if res.returncode:
    print((output / 'installation.log').read_text()[-10000:], flush=True)
    raise RuntimeError('Dependency installation failed')
sys.path.insert(0, str(root / 'src'))
sys.argv = {serve_argv!r}
from kinfer.serve import main
main()
'''
    (destination / 'serve_kernel.py').write_text(script, encoding='utf-8')
    metadata = {
        'id': f'{owner}/{slug}',
        'title': title,
        'code_file': 'serve_kernel.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_internet': True,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [],
        'competition_sources': [],
        'kernel_sources': list(kernel_sources or []),
        'model_sources': [],
    }
    write_json(destination / 'kernel-metadata.json', metadata)
    write_json(destination / 'bundle-manifest.json', {
        'sha256': digest, 'mode': 'serve', 'preset': preset, 'context': context,
        'account': str(account), 'metadata': metadata,
    })
    return metadata


def package(root, job_id, destination, slug_override=None, title_override=None):
    destination = Path(destination)
    protocol = read_json(config_path('protocol.json', root))
    enforce_context(protocol['context_tokens'])
    job = dict(read_json(config_path('jobs.json', root))[job_id])
    if slug_override:
        job['slug'] = slug_override
    if title_override:
        job['title'] = title_override

    _, encoded, digest = _zip_kinfer_source(root, job_override=(job_id, job))

    destination.mkdir(parents=True, exist_ok=True)
    script = f'''# Generated from Kinfer v2 source. No credentials are embedded.
import base64, hashlib, io, json, os, pathlib, subprocess, sys, time, zipfile
os.environ['KINF_EXPERIMENT_STARTED'] = str(time.time())
payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}
root = pathlib.Path('/tmp/kinfer-source')
root.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(payload)).extractall(root)
output = pathlib.Path('/kaggle/working/kinfer-results')
output.mkdir(parents=True, exist_ok=True)
(output / 'source-bundle.sha256').write_text({digest!r} + '\\n')
protocol = json.loads((root / 'src/kinfer/configs/protocol.json').read_text())
job = json.loads((root / 'src/kinfer/configs/jobs.json').read_text())[{job_id!r}]
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '60'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
print(json.dumps({{'event': 'install_start', 'job': {job_id!r}, 'engine': job['engine']}}), flush=True)
packages = [f"{{name}}=={{version}}" for name, version in protocol['packages'].items()
            if name != 'evalplus' or job.get('quality', False)]
if job.get('attach_dflash2', False) or job.get('attach_dflash2_gguf', False):
    packages += ['safetensors', 'gguf']
if job.get('quality', False):
    packages += ['pyarrow', 'nltk', 'langdetect', 'immutabledict', 'absl-py', 'fire']
with (output / 'installation.log').open('w') as log:
    res = subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', *packages],
                         stdout=log, stderr=subprocess.STDOUT)
if res.returncode:
    print((output / 'installation.log').read_text()[-10000:], flush=True)
    raise RuntimeError('Dependency installation failed')
sys.path.insert(0, str(root / 'src'))
sys.argv = ['kinfer.run', '--root', str(root), '--job', {job_id!r}, '--output', str(output)]
from kinfer.run import main
main()
'''
    (destination / 'experiment.py').write_text(script, encoding='utf-8')
    metadata = {
        'id': f"{job['owner']}/{job['slug']}",
        'title': job['title'],
        'code_file': 'experiment.py',
        'language': 'python',
        'kernel_type': 'script',
        'is_private': True,
        'enable_gpu': True,
        'enable_internet': True,
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': list(job.get('dataset_sources', [])),
        'competition_sources': [],
        'kernel_sources': list(job.get('kernel_sources', [])),
        'model_sources': [],
    }
    write_json(destination / 'kernel-metadata.json', metadata)
    write_json(destination / 'bundle-manifest.json', {
        'sha256': digest, 'job': job_id, 'account': job['account'], 'metadata': metadata,
    })
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('job')
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--destination', type=Path)
    p.add_argument('--slug', help='Optional slug override')
    args = p.parse_args()
    dest = args.destination or (args.root / 'scratch/remote' / args.job)
    print(json.dumps(package(args.root, args.job, dest, slug_override=args.slug), indent=2))


if __name__ == '__main__':
    main()
