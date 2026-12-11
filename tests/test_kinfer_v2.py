"""Fast CPU unit tests for Kinfer v2 (NInfer v3 Qwen4-35B-A3B multimodal dual-T4 stack)."""
import json
from pathlib import Path
import sqlite3
import struct
import pytest

from kinfer.common import config_path, enforce_context, enforce_sm75_kv, final_answer, read_json
from kinfer.control import parse_status
from kinfer.engines import create_server
from kinfer.measure import make_vision_test_png
from kinfer.package import package
from kinfer.serve import resolve
from kinfer.telemetry import summarize_nsys_sqlite


ROOT = Path(__file__).resolve().parents[1]


def test_configs_are_pinned_and_valid():
    protocol = read_json(config_path('protocol.json'))
    models = read_json(config_path('models.json'))
    jobs = read_json(config_path('jobs.json'))

    assert protocol['context_tokens'] == 65536
    assert protocol['stretch_contexts'] == [131072, 262144]
    assert protocol['vision_required'] is True
    assert list(protocol['runtime_pins'].keys()) == ['ninfer']
    assert len(protocol['runtime_pins']['ninfer']['revision']) == 40
    assert len(protocol['runtime_pins']['ninfer']['prebuilt']['sha256']) == 64

    for name, spec in models.items():
        assert spec['engine'] == 'ninfer'
        assert len(spec['model']['sha256']) == 64
        assert len(spec['engram']['sha256']) == 64
        assert spec['vision_bundled'] is True
        if 'dflash2_source' in spec:
            assert len(spec['dflash2_source']['weights_sha256']) == 64

    for job_id, job in jobs.items():
        assert job['model'] in models
        assert job['engine'] == 'ninfer'
        assert job['vision'] is True


def test_context_and_sm75_kv_invariants():
    enforce_context(65536)
    enforce_context(131072)
    enforce_context(262144)
    with pytest.raises(ValueError):
        enforce_context(32768)

    for ok in ('fp16', 'int8', 'k8v4', 'rk8v4', 'rk4v4'):
        enforce_sm75_kv(ok)
    for bad in ('bf16', 'BF16', 'bf16p', 'bfloat16'):
        with pytest.raises(ValueError):
            enforce_sm75_kv(bad)


def test_ninfer_server_args_cover_presets_dflash2_and_lookup(tmp_path):
    protocol = read_json(config_path('protocol.json'))
    bundle = {'model': tmp_path / 'model.ninfer', 'engram': tmp_path / 'ngram.ninfer', 'mmproj': None}

    tp_profile = {
        'id': 'test-ninfer-tp', 'split': 'tensor', 'tensor_split': '44,56', 'kv': 'rk8v4',
        'spec_type': 'dflash2', 'draft': 6, 'draft_min_p': 0.6,
        'tp_transport': 'host', 'tp_prompt_partials': 'bf16',
        'lookup_ngram': 8, 'lookup_draft_tokens': 7,
        'vision': True, 'vision_residency': 'overlay', 'context_tokens': 131072,
    }
    srv = create_server('ninfer', tmp_path / 'ninfer-serve', bundle, tp_profile, protocol, tmp_path / 'out')
    assert '--tensor-parallel' in srv.args
    assert srv.args[srv.args.index('--tensor-split') + 1] == '44,56'
    assert '--prefill-chunk' not in srv.args
    assert srv.args[srv.args.index('--kv-dtype') + 1] == 'rk8v4'
    assert srv.args[srv.args.index('--spec') + 1] == 'dflash2'
    assert srv.args[srv.args.index('--draft-tokens') + 1] == '6'
    assert srv.args[srv.args.index('--tensor-parallel-prompt-partials') + 1] == 'bf16'
    assert srv.args[srv.args.index('--lookup-ngram') + 1] == '8'
    assert srv.args[srv.args.index('--max-context') + 1] == '131072'


def test_vision_png_is_valid_384x256():
    png = make_vision_test_png()
    assert png.startswith(b'\x89PNG\r\n\x1a\n')
    width, height = struct.unpack('!II', png[16:24])
    assert (width, height) == (384, 256)


def test_packager_builds_valid_private_phase3_bundles(tmp_path):
    for job_id in ('phase3-quality-preset', 'phase3-fast-preset'):
        meta = package(ROOT, job_id, tmp_path / job_id)
        assert meta['is_private'] is True
        assert meta['machine_shape'] == 'NvidiaTeslaT4'
        assert (tmp_path / job_id / 'experiment.py').is_file()
        manifest = json.loads((tmp_path / job_id / 'bundle-manifest.json').read_text(encoding='utf-8'))
        assert len(manifest['sha256']) == 64


def test_serve_presets_and_helpers():
    engine, _, prof_q, _ = resolve(ROOT, preset='quality', context=65536)
    assert engine == 'ninfer' and prof_q['kv'] == 'int8' and prof_q['tensor_split'] == '44,56'
    assert prof_q['spec_type'] == 'dflash2' and prof_q['draft'] == 7 and prof_q['draft_min_p'] == 0.65
    assert 'lookup_ngram' not in prof_q and prof_q['tp_prompt_partials'] == 'bf16' and prof_q['ubatch'] == 2048
    assert prof_q['env']['NINFER_GDN_TWO_STAGE'] == '1'

    _, _, prof_q128, _ = resolve(ROOT, preset='quality', context=131072)
    assert prof_q128['kv'] == 'rk8v4' and prof_q128['ubatch'] == 2048

    _, _, prof_q256, _ = resolve(ROOT, preset='quality', context=262144)
    assert prof_q256['kv'] == 'rk4v4' and prof_q256['ubatch'] == 512

    _, spec_f, prof_f, _ = resolve(ROOT, preset='fast', context=65536, qsa_top_blocks=256)
    assert 'IQ2_S' in spec_f['model']['file']
    assert prof_f['kv'] == 'rk4v4' and prof_f['tensor_split'] == '44,56' and prof_f['ubatch'] == 2048
    assert prof_f['spec_type'] == 'dflash2' and prof_f['draft'] == 7 and prof_f['draft_min_p'] == 0.75
    assert 'lookup_ngram' not in prof_f and prof_f['env']['NINFER_QSA_TOP_BLOCKS'] == '256'

    _, _, prof_mtp, _ = resolve(ROOT, preset='quality', spec_type='mtp', draft=2, draft_min_p=0.5,
                                tensor_split='45,55', lookup_ngram=8, lookup_draft_tokens=5,
                                tp_prompt_partials='fp32', prefix_reuse=False,
                                host='0.0.0.0', port=9000, served_model_name='qwen4')
    assert prof_mtp['spec_type'] == 'mtp' and prof_mtp['lookup_ngram'] == 8 and prof_mtp['lookup_draft_tokens'] == 5
    assert prof_mtp['tensor_split'] == '45,55' and prof_mtp['tp_prompt_partials'] == 'fp32'
    assert prof_mtp['prefix_reuse'] is False and prof_mtp['host'] == '0.0.0.0' and prof_mtp['port'] == 9000
    assert prof_mtp['served_model_name'] == 'qwen4'

    assert final_answer({'content': '<think>plan</think>Final 42'}) == 'Final 42'
    assert final_answer({'content': '<think>unclosed'}) == ''
    assert parse_status('akshitad23/kinfer-v2-p3-quality-preset has status "KernelWorkerStatus.RUNNING"') == 'KernelWorkerStatus.RUNNING'


def test_phase3_profiles_construct_cleanly(tmp_path):
    from kinfer.run import _phase3_profiles
    protocol = read_json(config_path('protocol.json'))
    bundle = {'model': tmp_path / 'm.ninfer', 'engram': tmp_path / 'e.ninfer', 'mmproj': None}
    for mode in ('phase3_quality_preset', 'phase3_fast_preset'):
        entries = _phase3_profiles(mode, vision=True)
        assert len(entries) >= 4
        for profile, _, _ in entries:
            srv = create_server('ninfer', tmp_path / 'bin', bundle, profile, protocol, tmp_path / profile['id'])
            assert srv.context_tokens >= 65536


def test_nsys_sqlite_summarizer_categorizes_kernels(tmp_path):
    db_path = tmp_path / 'trace.sqlite'
    with sqlite3.connect(db_path) as db:
        db.execute('CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)')
        db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, deviceId INT, demangledName INT)')
        db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, deviceId INT, copyKind INT, bytes INT)')
        db.executemany('INSERT INTO StringIds VALUES (?, ?)', [
            (1, 'moe_gguf_decode_kernel'), (2, 'peer_write_scatter_kernel'), (3, 'dflash2_draft_kernel'),
        ])
        db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)', [
            (1000, 5000, 0, 1), (1000, 4000, 1, 1), (5000, 7000, 0, 2), (7000, 9000, 0, 3),
        ])
        db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (5000, 6000, 0, 1, 1048576)')
    summary = summarize_nsys_sqlite(db_path)
    assert summary['total_kernels'] == 4
    assert summary['memcpy']['total_mib'] == 1.0
    cats = {c['category'] for c in summary['categories']}
    assert {'moe_experts', 'tp_exchange', 'spec_draft'} <= cats


def test_serve_auth_redaction_and_kaggle_serve_packager(tmp_path):
    from kinfer.common import redact_args
    from kinfer.control import parse_tunnel_ready
    from kinfer.package import package_serve

    _, _, prof, protocol = resolve(ROOT, preset='fast', context=65536, api_key='sk-secret-123', cors=True)
    bundle = {'model': tmp_path / 'm.ninfer', 'engram': tmp_path / 'e.ninfer', 'mmproj': None}
    srv = create_server('ninfer', tmp_path / 'ninfer-serve', bundle, prof, protocol, tmp_path / 'out')
    assert '--api-key' in srv.args and '--cors' in srv.args
    assert 'sk-secret-123' not in redact_args(srv.args)
    assert srv.auth_headers() == {'Authorization': 'Bearer sk-secret-123'}

    meta = package_serve(
        ROOT, account='1', owner='ekanshkhullar', slug='kinfer-serve-fast-test',
        title='Kinfer Serve Fast Test', destination=tmp_path / 'serve-pkg',
        preset='fast', context=65536, api_key='sk-test-key', qsa_top_blocks=256,
        kernel_sources=['ekanshkhullar/kinfer-v2-p4-sm75-fork-v2-r2'],
    )
    assert meta['is_private'] is True
    assert meta['machine_shape'] == 'NvidiaTeslaT4'
    assert meta['kernel_sources'] == ['ekanshkhullar/kinfer-v2-p4-sm75-fork-v2-r2']
    assert 'sk-test-key' not in json.dumps(meta)
    assert (tmp_path / 'serve-pkg/serve_kernel.py').is_file()

    log_sample = (
        '{"event": "runtime_imported", "engine": "ninfer"}\n'
        '{"event": "tunnel_ready", "url": "https://abc-123.trycloudflare.com", "base_url": "https://abc-123.trycloudflare.com/v1"}\n'
    )
    tunnel_evt, runtime_mode = parse_tunnel_ready(log_sample)
    assert runtime_mode == 'sm75_fork'
    assert tunnel_evt['base_url'] == 'https://abc-123.trycloudflare.com/v1'


def test_import_runtime_archive_prefers_sm75_fork(tmp_path):
    import hashlib
    import tarfile
    from kinfer.engines.base import import_runtime_archive

    protocol = read_json(config_path('protocol.json'))
    spec = protocol['runtime_pins']['ninfer']
    fork_rev = spec['sm75_fork']['revision']

    inp = tmp_path / 'input/sm75-fork'
    inp.mkdir(parents=True)
    bin_src = tmp_path / 'fake-bin'
    bin_src.write_bytes(b'#!/bin/sh\necho ok\n')
    bin_src.chmod(0o755)
    bin_sha = hashlib.sha256(bin_src.read_bytes()).hexdigest()

    archive = inp / 'ninfer-runtime.tar.gz'
    with tarfile.open(archive, 'w:gz') as tf:
        tf.add(bin_src, arcname='runtime-ninfer/build/apps/ninfer-serve')
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()

    (inp / 'ninfer-runtime-artifact.json').write_text(json.dumps({
        'status': 'compiled_and_exported',
        'cuda_architecture': 75,
        'source': {'repo': spec['repo'], 'revision': fork_rev},
        'binary_sha256': bin_sha,
        'archive_sha256': archive_sha,
    }), encoding='utf-8')

    imported = import_runtime_archive(
        'ninfer', 'ninfer-runtime-artifact.json', 'ninfer-runtime.tar.gz',
        'runtime-ninfer/build/apps/ninfer-serve', spec,
        tmp_path / 'scratch', tmp_path / 'out',
        inputs=tmp_path / 'input',
        accepted_revisions=[fork_rev, spec['revision']],
    )
    assert imported is not None and imported.is_file()


def test_kaggle_multi_account_store_and_bench_formatter(tmp_path, monkeypatch):
    from kinfer.bench import format_benchmark_table
    from kinfer.kaggle_auth import (
        load_accounts,
        parse_gpu_remaining_hours,
        redact_secrets,
        save_accounts,
    )

    acc_file = tmp_path / 'accounts.env'
    monkeypatch.setenv('KINFER_ACCOUNTS_FILE', str(acc_file))
    for k in list(k for k in __import__('os').environ if k.startswith('KAGGLE_API_TOKEN')):
        monkeypatch.delenv(k, raising=False)

    save_accounts({
        '1': {'variable': 'KAGGLE_API_TOKEN_1', 'token': 'KGAT_fake_token_one'},
        '2': {'variable': 'KAGGLE_API_TOKEN_2', 'token': 'user2:secretkey2'},
    })
    loaded = load_accounts()
    assert sorted(loaded.keys()) == ['1', '2']
    assert loaded['1']['token'] == 'KGAT_fake_token_one'
    assert loaded['2']['token'] == 'user2:secretkey2'
    assert 'KGAT_fake_token_one' not in redact_secrets('err KGAT_fake_token_one sk-kinfer-abc', loaded)

    quota_txt = (
        'resource  used   remaining  total   refreshAt\n'
        'GPU       11.39h  18.61h     30.00h  2026-12-12T00:00:00\n'
    )
    assert parse_gpu_remaining_hours(quota_txt) == 18.61

    table = format_benchmark_table({
        'url': 'https://demo.trycloudflare.com',
        'model': 'kinfer',
        'code': {'completion_tokens': 256, 'ttft_s': 0.55, 'tps': 168.2},
        'prose': {'completion_tokens': 256, 'ttft_s': 0.52, 'tps': 199.6},
        'median_tps': 183.9,
    })
    assert '168.2 t/s' in table and '199.6 t/s' in table and '183.9 t/s' in table


def test_intro_banner_emblem_and_shine():
    import io
    from kinfer.banner import EMBLEM_LINES, WORDMARK_LINES, _render_frame, render_intro_banner

    assert len(EMBLEM_LINES) == 15
    assert len(WORDMARK_LINES) == 5
    buf = io.StringIO()
    render_intro_banner(stream=buf, animate=False, compact=False)
    out = buf.getvalue()
    assert '██  ██  ██  ██  ██  ██████  ██████  █████' in out
    assert 'v0.1.0' in out and 'Dual-T4 on Kaggle' not in out

    lit = _render_frame(WORDMARK_LINES, ray_pos=4.0, use_color=True)
    assert any('\x1b[1m' in line and '\x1b[38;2;' in line for line in lit)


def test_ui_panel_table_and_select_fallback(monkeypatch):
    from kinfer import ui

    box = ui.panel('Kinfer', [('Accounts', '5 configured'), ('Server', 'none')]).splitlines()
    assert len({len(line) for line in box}) == 1
    assert box[0].startswith('╭─ Kinfer') and box[-1].startswith('╰')

    tbl = ui.table(['Workload', 'TPS'], [['Code', '168.2 t/s'], ['Median', '182.4 t/s']], emphasize_last=True)
    assert '168.2 t/s' in tbl and tbl.count('─') > 0

    monkeypatch.setattr('builtins.input', lambda _prompt='': '2')
    assert ui.select('Preset', [('fast', 'a'), ('quality', 'b')]) == 1
    monkeypatch.setattr('builtins.input', lambda _prompt='': 'q')
    assert ui.select('Preset', ['fast', 'quality']) is None


def test_normalize_token_and_no_bare_killpg():
    from kinfer.kaggle_auth import normalize_token

    assert normalize_token('  KGAT_abc123  ') == 'KGAT_abc123'
    assert normalize_token('"KGAT_abc123"') == 'KGAT_abc123'
    assert normalize_token('KAGGLE_API_TOKEN_5="KGAT_abc123"') == 'KGAT_abc123'
    assert normalize_token("export KAGGLE_API_TOKEN='KGAT_abc123'") == 'KGAT_abc123'
    # Ensure os.killpg is only called inside common.terminate_process (guarded by hasattr).
    for py in (ROOT / 'src/kinfer').rglob('*.py'):
        if py.name == 'common.py':
            continue
        assert 'os.killpg' not in py.read_text(encoding='utf-8'), f'unguarded os.killpg in {py}'


def test_client_auto_attach_sync_and_detach(tmp_path, monkeypatch):
    import zipfile
    from kinfer.clients import CLIENTS, attach_client, client_config_path, detach_client, sync_connected_clients
    from kinfer.package import _zip_kinfer_source

    assert set(CLIENTS) == {'opencode', 'codex', 'pi', 'claude'}
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / '.config'))
    monkeypatch.setenv('KINFER_ACCOUNTS_FILE', str(tmp_path / '.config/kinfer/accounts.env'))

    # Seed pre-existing user configs to confirm non-destructive merge.
    oc = client_config_path('opencode')
    oc.parent.mkdir(parents=True, exist_ok=True)
    oc.write_text(json.dumps({'provider': {'existing': {'name': 'KeepMe'}}}) + '\n', encoding='utf-8')

    cx = client_config_path('codex')
    cx.parent.mkdir(parents=True, exist_ok=True)
    cx.write_text('model = "gpt-5"\nmodel_provider = "openai"\n', encoding='utf-8')

    cl = client_config_path('claude')
    cl.parent.mkdir(parents=True, exist_ok=True)
    cl.write_text(json.dumps({'env': {'ANTHROPIC_MODEL': 'claude-orig', 'OTHER': '1'}}) + '\n', encoding='utf-8')

    session1 = {
        'url': 'https://one.trycloudflare.com',
        'base_url': 'https://one.trycloudflare.com/v1',
        'api_key': 'sk-kinfer-key1',
        'model': 'kinfer-Qwen4-35B',
        'context': 131072,
        'preset': 'fast',
    }
    for cid in ('opencode', 'codex', 'pi', 'claude'):
        attach_client(cid, session1)

    oc_data = json.loads(oc.read_text(encoding='utf-8'))
    assert 'existing' in oc_data['provider']
    assert oc_data['provider']['kinfer']['options']['baseURL'] == 'https://one.trycloudflare.com/v1'
    assert oc_data['provider']['kinfer']['models']['kinfer-Qwen4-35B']['limit']['context'] == 131072

    cx_text = cx.read_text(encoding='utf-8')
    assert 'model = "gpt-5"' in cx_text and '[profiles.kinfer]' in cx_text and 'wire_api = "responses"' in cx_text

    pi_data = json.loads(client_config_path('pi').read_text(encoding='utf-8'))
    assert pi_data['providers']['kinfer']['baseUrl'] == 'https://one.trycloudflare.com/v1'
    assert pi_data['providers']['kinfer']['models'][0]['contextWindow'] == 131072

    cl_data = json.loads(cl.read_text(encoding='utf-8'))
    assert cl_data['env']['ANTHROPIC_BASE_URL'] == 'https://one.trycloudflare.com'
    assert cl_data['env']['ANTHROPIC_MODEL'] == 'kinfer-Qwen4-35B'
    assert cl_data['env']['OTHER'] == '1'

    # Auto-sync updates all 4 to a fresh tunnel URL.
    session2 = {**session1, 'url': 'https://two.trycloudflare.com', 'base_url': 'https://two.trycloudflare.com/v1', 'api_key': 'sk-kinfer-key2'}
    synced = sync_connected_clients(session2)
    assert len(synced) == 4
    assert json.loads(oc.read_text(encoding='utf-8'))['provider']['kinfer']['options']['baseURL'] == 'https://two.trycloudflare.com/v1'
    assert 'https://two.trycloudflare.com/v1' in cx.read_text(encoding='utf-8')
    assert json.loads(cl.read_text(encoding='utf-8'))['env']['ANTHROPIC_BASE_URL'] == 'https://two.trycloudflare.com'

    # Detach removes only Kinfer entries and restores pre-existing Claude env.
    for cid in ('opencode', 'codex', 'pi', 'claude'):
        detach_client(cid)
    assert 'kinfer' not in json.loads(oc.read_text(encoding='utf-8'))['provider']
    assert 'existing' in json.loads(oc.read_text(encoding='utf-8'))['provider']
    assert '[profiles.kinfer]' not in cx.read_text(encoding='utf-8') and 'model = "gpt-5"' in cx.read_text(encoding='utf-8')
    assert json.loads(cl.read_text(encoding='utf-8'))['env'] == {'ANTHROPIC_MODEL': 'claude-orig', 'OTHER': '1'}

    # Zip source bundle must always use POSIX forward slashes (even when packaged on Windows).
    payload, _, _ = _zip_kinfer_source(ROOT)
    with zipfile.ZipFile(__import__('io').BytesIO(payload)) as zf:
        names = zf.namelist()
        assert names and all('\\' not in n for n in names)
        assert 'src/kinfer/configs/protocol.json' in names


def test_default_model_name_and_custom_client_snippets():
    from kinfer.cli import custom_client_details
    from kinfer.common import DEFAULT_SERVED_MODEL_NAME
    from kinfer.serve import resolve

    assert DEFAULT_SERVED_MODEL_NAME == 'kinfer-Qwen4-35B'
    _, _, prof, _ = resolve(ROOT, preset='fast')
    assert prof['served_model_name'] == 'kinfer-Qwen4-35B'

    det = custom_client_details({
        'url': 'https://demo.trycloudflare.com',
        'base_url': 'https://demo.trycloudflare.com/v1',
        'api_key': 'sk-kinfer-demo',
    })
    assert det['model'] == 'kinfer-Qwen4-35B'
    assert 'export OPENAI_BASE_URL="https://demo.trycloudflare.com/v1"' in det['bash']
    assert 'export OPENAI_API_KEY="sk-kinfer-demo"' in det['bash']
    assert 'export OPENAI_MODEL="kinfer-Qwen4-35B"' in det['bash']
    assert '$env:OPENAI_BASE_URL="https://demo.trycloudflare.com/v1"' in det['powershell']
    assert '$env:OPENAI_API_KEY="sk-kinfer-demo"' in det['powershell']
    assert '$env:OPENAI_MODEL="kinfer-Qwen4-35B"' in det['powershell']
