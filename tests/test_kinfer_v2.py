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
    assert engine == 'ninfer' and prof_q['kv'] == 'int8' and prof_q['tensor_split'] == '48,52'
    assert prof_q['spec_type'] == 'dflash2' and prof_q['draft'] == 7 and prof_q['draft_min_p'] == 0.55
    assert 'lookup_ngram' not in prof_q and prof_q['tp_prompt_partials'] == 'bf16' and prof_q['ubatch'] == 2048
    assert prof_q['env']['NINFER_GDN_TWO_STAGE'] == '1' and prof_q['env']['NINFER_HC_DP4A'] == '1'
    assert '--experts-per-token' in prof_q['extra_args'] and '--qsa-indexer-dtype' in prof_q['extra_args']

    _, _, prof_q128, _ = resolve(ROOT, preset='quality', context=131072)
    assert prof_q128['kv'] == 'rk8v4' and prof_q128['ubatch'] == 2048 and prof_q128['tensor_split'] == '44,56'

    _, _, prof_q256, _ = resolve(ROOT, preset='quality', context=262144)
    assert prof_q256['kv'] == 'rk4v4' and prof_q256['ubatch'] == 512 and prof_q256['tensor_split'] == '44,56'

    _, spec_f, prof_f, _ = resolve(ROOT, preset='fast', context=65536, qsa_top_blocks=256)
    assert 'IQ2_S' in spec_f['model']['file']
    assert prof_f['kv'] == 'rk4v4' and prof_f['tensor_split'] == '50,50' and prof_f['ubatch'] == 2048
    assert prof_f['spec_type'] == 'dflash2' and prof_f['draft'] == 7 and prof_f['draft_min_p'] == 0.65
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
    with pytest.raises(RuntimeError, match='pinned SM75'):
        import_runtime_archive(
            'ninfer', 'ninfer-runtime-artifact.json', 'ninfer-runtime.tar.gz',
            'runtime-ninfer/build/apps/ninfer-serve', spec, tmp_path / 'scratch', tmp_path / 'out',
            inputs=tmp_path / 'input', accepted_revisions=[fork_rev], dataset='owner/sm75-fork/1',
        )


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
    assert '168.2 tps' in table and '199.6 tps' in table and '183.9 tps' in table


def test_intro_banner_emblem_and_shine():
    import io
    from kinfer import __version__
    from kinfer.banner import EMBLEM_LINES, WORDMARK_LINES, _render_frame, render_intro_banner

    assert len(EMBLEM_LINES) == 15
    assert len(WORDMARK_LINES) == 5
    buf = io.StringIO()
    render_intro_banner(stream=buf, animate=False, compact=False)
    out = buf.getvalue()
    assert '██  ██  ██  ██  ██  ██████  ██████  █████' in out
    assert f'v{__version__}' in out and 'Dual-T4 on Kaggle' not in out

    lit = _render_frame(WORDMARK_LINES, ray_pos=4.0, use_color=True)
    assert any('\x1b[1m' in line and '\x1b[38;2;' in line for line in lit)


def test_resolve_attaches_calibrated_t4_device_profile():
    from kinfer.serve import resolve

    _, _, profile, _ = resolve(None, preset='fast')
    prof_path = Path(profile['env']['NINFER_DEVICE_PROFILES'])
    assert prof_path.name == 't4-device-profile.json' and prof_path.is_file()
    data = json.loads(prof_path.read_text(encoding='utf-8'))
    assert data['devices'][0]['hardware_class'] == 'nvidia-tesla-t4-sm75'
    assert len(data['devices'][0]['routes']) >= 100


def test_ui_panel_table_and_select_fallback(monkeypatch):
    from kinfer import ui

    box = ui.panel('Kinfer', [('Accounts', '5 configured'), ('Server', 'none')]).splitlines()
    assert len({len(line) for line in box}) == 1
    assert box[0].startswith('╭─ Kinfer') and box[-1].startswith('╰')

    tbl = ui.table(['Workload', 'TPS'], [['Code', '168.2 tps'], ['Median', '182.4 tps']], emphasize_last=True)
    assert '168.2 tps' in tbl and tbl.count('─') > 0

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

    # Seed pre-existing user configs (including Windows UTF-8 BOM & legacy CRLF Codex profile)
    # to confirm non-destructive merge and clean migration.
    oc = client_config_path('opencode')
    oc.parent.mkdir(parents=True, exist_ok=True)
    oc.write_bytes(b'\xef\xbb\xbf' + (json.dumps({'provider': {'existing': {'name': 'KeepMe'}}}) + '\n').encode('utf-8'))

    cx = client_config_path('codex')
    cx_legacy = cx.parent / 'config.toml'
    cx.parent.mkdir(parents=True, exist_ok=True)
    cx_legacy.write_bytes(
        b'\xef\xbb\xbfmodel = "gpt-5"\r\nmodel_provider = "openai"\r\n\r\n'
        b'# >>> kinfer >>>\r\n[profiles.kinfer]\r\nmodel = "old"\r\n# <<< kinfer <<<\r\n'
    )

    cl = client_config_path('claude')
    cl.parent.mkdir(parents=True, exist_ok=True)
    cl.write_bytes(b'\xef\xbb\xbf' + (json.dumps({'env': {'ANTHROPIC_MODEL': 'claude-orig', 'OTHER': '1'}}) + '\n').encode('utf-8'))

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

    assert cx.name == 'config.toml'
    cx_text = cx.read_text(encoding='utf-8')
    assert 'model_provider = "kinfer"' in cx_text and 'wire_api = "responses"' in cx_text
    assert 'model_context_window = 131072' in cx_text and '[profiles.kinfer]' not in cx_text
    assert (cx.parent / 'kinfer.config.toml').is_file()
    assert (cx.parent / 'kinfer-models.json').is_file()

    pi_data = json.loads(client_config_path('pi').read_text(encoding='utf-8'))
    assert pi_data['providers']['kinfer']['baseUrl'] == 'https://one.trycloudflare.com/v1'
    assert pi_data['providers']['kinfer']['models'][0]['contextWindow'] == 131072
    assert pi_data['providers']['kinfer']['models'][0]['maxTokens'] == 16384
    assert 'maxOutputTokens' not in pi_data['providers']['kinfer']['models'][0]

    cl_data = json.loads(cl.read_text(encoding='utf-8'))
    assert cl_data['env']['ANTHROPIC_BASE_URL'] == 'https://one.trycloudflare.com'
    assert cl_data['env']['ANTHROPIC_MODEL'] == 'kinfer-Qwen4-35B'
    assert cl_data['env']['CLAUDE_CODE_DISABLE_1M_CONTEXT'] == '1'
    assert cl_data['env']['CLAUDE_CODE_MAX_CONTEXT_TOKENS'] == '131072'
    assert cl_data['env']['CLAUDE_CODE_AUTO_COMPACT_WINDOW'] == '131072'
    assert cl_data['env']['OTHER'] == '1'

    # Auto-sync updates all 4 to a fresh tunnel URL and 64K context clears AUTO_COMPACT_WINDOW (<100K floor).
    session2 = {**session1, 'url': 'https://two.trycloudflare.com', 'base_url': 'https://two.trycloudflare.com/v1', 'api_key': 'sk-kinfer-key2', 'context': 65536}
    synced = sync_connected_clients(session2)
    assert len(synced) == 4
    assert json.loads(oc.read_text(encoding='utf-8'))['provider']['kinfer']['options']['baseURL'] == 'https://two.trycloudflare.com/v1'
    assert 'https://two.trycloudflare.com/v1' in cx.read_text(encoding='utf-8')
    cl_data2 = json.loads(cl.read_text(encoding='utf-8'))
    assert cl_data2['env']['ANTHROPIC_BASE_URL'] == 'https://two.trycloudflare.com'
    assert cl_data2['env']['CLAUDE_CODE_MAX_CONTEXT_TOKENS'] == '65536'
    assert 'CLAUDE_CODE_AUTO_COMPACT_WINDOW' not in cl_data2['env']

    # Detach removes only Kinfer entries and restores pre-existing Codex and Claude configs.
    for cid in ('opencode', 'codex', 'pi', 'claude'):
        detach_client(cid)
    assert 'kinfer' not in json.loads(oc.read_text(encoding='utf-8'))['provider']
    assert 'existing' in json.loads(oc.read_text(encoding='utf-8'))['provider']
    assert not (cx.parent / 'kinfer.config.toml').exists()
    assert not (cx.parent / 'kinfer-models.json').exists()
    restored_codex = cx.read_text(encoding='utf-8')
    assert '[profiles.kinfer]' not in restored_codex and '[model_providers.kinfer]' not in restored_codex
    assert 'model = "gpt-5"' in restored_codex and 'model_provider = "openai"' in restored_codex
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


@pytest.mark.parametrize('preset', ['fast', 'quality'])
def test_dataset_kernel_uses_mounted_files(tmp_path, preset):
    from kinfer.package import package_serve
    from kinfer.serve import mounted_bundle

    _, spec, _, protocol = resolve(ROOT, preset=preset)
    dataset = protocol['serve_dataset']
    pkg = tmp_path / 'kernel'
    args = (ROOT, '1', 'owner', 'serve-test', 'Serve Test', pkg)
    meta = package_serve(*args, preset=preset)
    script = (pkg / 'serve_kernel.py').read_text(encoding='utf-8')
    compile(script, 'serve_kernel.py', 'exec')
    assert meta['dataset_sources'] == [dataset] and not meta['kernel_sources']
    assert '--dataset' in script and "'pip'" not in script
    attach = preset == 'quality'
    owner, slug, _ = dataset.split('/')
    root = tmp_path / 'datasets' / owner / slug if attach else tmp_path / slug
    root.mkdir(parents=True)
    model = spec['attached_model'] if attach else spec['model']
    for pin in (model, spec['engram']):
        (root / pin['file']).write_bytes(b'test')
        pin['size'] = 4
    bundle = mounted_bundle(spec, dataset, attach, tmp_path)
    assert bundle['model'] == root / model['file']
    assert bundle['engram'] == root / spec['engram']['file']
    bundle['engram'].write_bytes(b'')
    with pytest.raises(RuntimeError, match='truncated'):
        mounted_bundle(spec, dataset, attach, tmp_path)
    assert not package_serve(*args, preset=preset, use_dataset=False)['dataset_sources']
    script = (pkg / 'serve_kernel.py').read_text(encoding='utf-8')
    compile(script, 'serve_kernel.py', 'exec')
    assert "'pip'" not in script and '--dataset' not in script
    assert 'main(kaggle=True)' in script


@pytest.fixture
def queued_launch(monkeypatch, tmp_path):
    from kinfer import control
    from types import SimpleNamespace

    now = [0]
    calls = []
    statuses = []
    def command(account, args, timeout):
        calls.append(args[1])
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    def status(job):
        value = statuses.pop(0)
        if value == 'interrupt':
            raise KeyboardInterrupt()
        return {'status': value, 'raw': str(value), 'returncode': 0}

    monkeypatch.setattr(control, 'time', SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda n: now.__setitem__(0, now[0] + n),
        strftime=lambda *a: 'mock', gmtime=lambda: None))
    monkeypatch.setattr(control, 'ensure_kaggle_cli', lambda **kw: None)
    monkeypatch.setattr(control, 'resolve_account_owner', lambda account: 'test')
    monkeypatch.setattr(control, 'call_kaggle', command)
    monkeypatch.setattr(control, 'get_status', status)
    monkeypatch.setattr(control, '_default_session_file', lambda: tmp_path / 'session.json')
    monkeypatch.setattr(control, 'package_serve', lambda *a, **kw: None)
    return control, calls, statuses


def test_default_queue_window_rechecks_at_deadline(queued_launch):
    control, calls, statuses = queued_launch
    statuses.extend(['QUEUED'] * 7 + ['RUNNING'])
    session = control.launch_kaggle_serve(account='1', wait_ready=False)
    assert calls == ['push', 'delete', 'push']
    assert session['running_s'] == 20 and session['attempts'] == 2


def test_retry_until_running(queued_launch):
    control, calls, statuses = queued_launch
    statuses.extend(['KernelWorkerStatus.QUEUED'] * 10 + ['KernelWorkerStatus.RUNNING'])
    session = control.launch_kaggle_serve(account='1', queue_wait_seconds=1, wait_ready=False)
    assert calls == ['push', 'delete'] * 10 + ['push']
    assert session['attempts'] == 11 and session['slug'].endswith('-r11')
    assert session['dataset'] and session['kernel_sources'] == []


@pytest.mark.parametrize('status', [None, 'ERROR', 'COMPLETE', 'CANCELLED'])
def test_never_delete_unknown_or_terminal_job(queued_launch, status):
    control, calls, statuses = queued_launch
    statuses.append(status)
    with pytest.raises(RuntimeError):
        control.launch_kaggle_serve(account='1', queue_wait_seconds=1)
    assert calls == ['push']


def test_retry_limit_and_cancel(queued_launch):
    control, calls, statuses = queued_launch
    statuses.extend(['QUEUED', 'interrupt', 'QUEUED', 'interrupt', 'RUNNING'])
    with pytest.raises(TimeoutError):
        control.launch_kaggle_serve(account='1', queue_wait_seconds=1, max_retries=1)
    with pytest.raises(KeyboardInterrupt):
        control.launch_kaggle_serve(account='1')
    with pytest.raises(KeyboardInterrupt):
        control.launch_kaggle_serve(account='1')
    assert calls == ['push', 'delete', 'push', 'delete', 'push']


def test_delete_failure_aborts_retry(queued_launch, monkeypatch):
    control, calls, statuses = queued_launch
    statuses.append('QUEUED')
    run = control.call_kaggle

    def fail_delete(account, args, timeout):
        result = run(account, args, timeout)
        if args[1] == 'delete':
            result.returncode = 1
        return result

    monkeypatch.setattr(control, 'call_kaggle', fail_delete)
    with pytest.raises(RuntimeError, match='delete queued kernel'):
        control.launch_kaggle_serve(account='1', queue_wait_seconds=1)
    assert calls == ['push', 'delete']


def test_skip_auth_for_polls(monkeypatch):
    from kinfer import kaggle_auth
    from types import SimpleNamespace

    calls = []
    def popen(args, **kwargs):
        calls.append(args)
        assert kwargs['env']['KAGGLE_API_TOKEN'] == 'test'
        return SimpleNamespace(args=args, returncode=0, communicate=lambda timeout: ('ok', ''))

    monkeypatch.setattr(kaggle_auth, 'load_accounts', lambda: {'1': {'token': 'test'}})
    monkeypatch.setattr(kaggle_auth, 'ensure_kaggle_cli', lambda **kw: 'kaggle')
    monkeypatch.setattr(kaggle_auth.subprocess, 'Popen', popen)
    for action in ('status', 'output', 'logs'):
        kaggle_auth.run_kaggle(1, ['kernels', action, 'owner/test'])
    assert [args[2] for args in calls] == ['status', 'output', 'logs']


def test_cloudflare_retry_after_rate_limit(monkeypatch, tmp_path):
    from kinfer import tunnel

    instance = tunnel.CloudflareTunnel('http://localhost', tmp_path, tmp_path)
    delays = []
    def connect():
        if len(delays) < 2:
            raise RuntimeError('quick tunnel provisioning failed with status 429')

    monkeypatch.setattr(instance, '_connect_once', connect)
    monkeypatch.setattr(tunnel.time, 'sleep', delays.append)
    instance.connect()
    assert delays == [10, 20]


def test_startup_stream_timing_includes_queue_and_ignores_empty_deltas(monkeypatch):
    from kinfer import control
    from io import BytesIO
    from types import SimpleNamespace

    ticks = iter([10, 11, 12, 13, 15])
    monkeypatch.setattr(control, 'time', SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(control, 'request_json', lambda *a, **kw: {'status': 'ok'})
    stream = BytesIO(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
                     b'data: {"choices":[{"delta":{"content":"READY"}}]}\ndata: [DONE]\n')
    monkeypatch.setattr(control.urllib.request, 'urlopen', lambda *a, **kw: stream)
    result = control.smoke_endpoint('https://example.test', launch_start=2)
    assert result['launch_to_first_token_s'] == 11
    assert result['ttft_s'] == 1 and result['reply_preview'] == 'READY'


def test_dataset_startup_and_cleanup(monkeypatch, tmp_path):
    import sys
    import threading
    from kinfer import serve

    tunnel_started = threading.Event()
    events = []
    class Server:
        base = 'http://127.0.0.1:8080'
        on_started = None

        def __enter__(self):
            if self.on_started:
                self.on_started('http://127.0.0.1:12345')
            assert tunnel_started.wait(3)
            events.append('loaded')
            return self

        def __exit__(self, *_):
            events.append('stopped')

    class Tunnel:
        def __init__(self, *args):
            self.target_url = args[0]

        def connect(self):
            assert self.target_url.endswith((':12345', ':8080'))
            tunnel_started.set()

        def verify(self):
            events.append('verified')
            raise RuntimeError('test shutdown')

        def close(self):
            events.append('closed')

    monkeypatch.setattr(sys, 'argv', ['kinfer', '--dataset', '--tunnel', '--preset', 'quality',
                                     '--binary', 'fake', '--output', str(tmp_path)])
    monkeypatch.setattr(serve, 'environment', lambda *a, **kw: None)
    monkeypatch.setattr(serve, 'CloudflareTunnel', Tunnel)
    monkeypatch.setattr(serve, 'create_server', lambda *a: Server())
    monkeypatch.setattr(serve, 'mounted_bundle', lambda spec, dataset, attach: {
        'model': spec['attached_model']['sha256'], 'engram': spec['engram']['sha256']})
    roots = read_json(config_path('protocol.json')).get('chunk_sha256_8mib', {})
    monkeypatch.setattr(serve, '_mounted_sha256', lambda path, workers: roots[path])
    monkeypatch.setattr(serve, 'sha256_file', lambda path: path)
    monkeypatch.setattr(serve, 'download_model_bundle', lambda *a: pytest.fail('unexpected download'))
    monkeypatch.setattr(serve, 'attach_dflash2_q8_0', lambda *a: pytest.fail('unexpected rewrite'))
    with pytest.raises(RuntimeError, match='test shutdown'):
        serve.main(kaggle=True)
    assert events == ['loaded', 'verified', 'stopped', 'closed']
    events.clear()
    monkeypatch.setattr(serve, '_mounted_sha256', lambda *args: 'bad')
    monkeypatch.setattr(serve, 'sha256_file', lambda path: 'bad')
    sys.argv.extend(['--port', '0'])
    with pytest.raises(RuntimeError, match='SHA-256 mismatch'):
        serve.main()
    assert events == ['loaded', 'stopped', 'closed']


def test_mounted_hash_covers_partial_final_chunk(tmp_path):
    import hashlib
    from kinfer.serve import _mounted_sha256, _verify_bundle

    path = tmp_path / 'mounted.ninfer'
    path.write_bytes(bytes(range(251)) * 97)
    data = path.read_bytes()
    hashes = [hashlib.sha256(data[i:i+1031]).digest() for i in range(0, len(data), 1031)]
    assert _mounted_sha256(path, workers=4, chunk=1031) == hashlib.sha256(b''.join(hashes)).hexdigest()
    pin = {'file': path.name, 'sha256': hashlib.sha256(data).hexdigest()}
    roots = {pin['sha256']: hashlib.sha256(bytes.fromhex(pin['sha256'])).hexdigest()}
    bundle = {'model': path, 'engram': path}
    _verify_bundle(bundle, pin, pin, roots)
    path.write_bytes(data[::-1])
    with pytest.raises(RuntimeError, match='SHA-256 mismatch'):
        _verify_bundle(bundle, pin, pin, roots)


def test_rate_limited_push_reuses_same_package(queued_launch, monkeypatch):
    control, calls, statuses = queued_launch
    statuses.append('RUNNING')
    run = control.call_kaggle
    paths = []

    def throttled(account, args, timeout):
        paths.append(args[3])
        result = run(account, args, timeout)
        if len(paths) < 3:
            result.returncode = 1
            result.stderr = '429 Client Error: Too Many Requests'
        return result

    monkeypatch.setattr(control, 'call_kaggle', throttled)
    session = control.launch_kaggle_serve(account='1', wait_ready=False)
    assert session['attempts'] == 1 and session['running_s'] == 183
    assert len(set(paths)) == 1 and calls == ['push'] * 3


def test_mounted_model_buffering(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess
    import sys
    from kinfer.serve import _buffer_mounted_model

    if sys.platform != 'linux' or not shutil.which('cc'):
        pytest.skip('Only the Kaggle Linux worker builds the model reader')
    profile = {'env': {'NINFER_QSA_TOP_BLOCKS': '256'}}
    model = tmp_path / 'model.ninfer'
    model.write_bytes(bytes(range(251)) * 53000)
    other = tmp_path / 'other.ninfer'
    other.touch()
    _buffer_mounted_model(profile, model, tmp_path)
    assert profile['env']['NINFER_QSA_TOP_BLOCKS'] == '256'
    assert profile['env']['KINFER_MOUNTED_MODEL'] == str(model)
    marker = tmp_path / 'engram.start'
    profile['env'].update(KINFER_MOUNTED_ENGRAM=str(other), KINFER_ENGRAM_START=str(marker))
    subprocess.run([sys.executable, '-c', """
import fcntl, os, sys
with open(sys.argv[1], 'rb') as model:
    os.posix_fadvise(model.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
    assert not os.path.exists(os.environ['KINFER_ENGRAM_START'])
with open(sys.argv[2], 'rb') as table:
    os.posix_fadvise(table.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
    assert os.path.exists(os.environ['KINFER_ENGRAM_START'])
for path, direct in zip(sys.argv[1:], (False, True)):
    fd = os.open(path, os.O_DIRECT | os.O_RDONLY)
    assert bool(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT) == direct
    os.close(fd)
with open(sys.argv[1], 'rb') as model:
    data = model.read()
    assert os.pread(model.fileno(), len(data), 0) == data
    assert os.pread(model.fileno(), len(data), 23) == data[23:]
""", str(model), str(other)], env={**os.environ, **profile['env']}, check=True)
    monkeypatch.setenv('PATH', '')
    fallback = {}
    _buffer_mounted_model(fallback, model, tmp_path)
    assert not fallback


def test_auto_mode_races_two_accounts_and_deletes_loser(monkeypatch, tmp_path):
    import subprocess
    import threading
    from kinfer import control

    deleted = []
    deleted_evt = threading.Event()
    monkeypatch.setattr(control, 'ensure_kaggle_cli', lambda auto_install=True: 'kaggle')
    monkeypatch.setattr(control, 'package_serve', lambda *a, **kw: None)
    monkeypatch.setattr(control, '_save_session', lambda s, r=None: tmp_path / 'session.json')
    monkeypatch.setattr(control.time, 'sleep', lambda _s: None)

    def fake_call(account, args, timeout=120):
        if args[:2] == ['kernels', 'delete']:
            deleted.append((account, args[2]))
            deleted_evt.set()
        return subprocess.CompletedProcess(['kaggle', *args], 0, 'ok', '')

    def fake_status(job):
        # Account 2 wins immediately while account 1 stays QUEUED.
        st = 'KernelWorkerStatus.RUNNING' if job['account'] == '2' else 'KernelWorkerStatus.QUEUED'
        return {'handle': f"{job['owner']}/{job['slug']}", 'status': st, 'returncode': 0, 'raw': st}

    monkeypatch.setattr(control, 'call_kaggle', fake_call)
    monkeypatch.setattr(control, 'get_status', fake_status)

    infos = [
        {'account': '1', 'username': 'user1', 'ok': True, 'gpu_remaining_hours': 28.0},
        {'account': '2', 'username': 'user2', 'ok': True, 'gpu_remaining_hours': 27.0},
    ]
    sess = control.launch_kaggle_serve(
        preset='fast', account='auto', wait_ready=False, account_infos=infos,
    )
    assert sess['account'] == '2' and sess['owner'] == 'user2' and sess['attempts'] == 1
    assert deleted_evt.wait(2.0)
    assert deleted and deleted[0][0] == '1'


def test_anti_loop_harmonic_mat_and_non_repeating_corpus():
    from kinfer.bench import format_benchmark_table
    from kinfer.measure import (
        detect_repetition_loop,
        harmonic_mean_tps,
        has_repeated_ngram,
        mean_accepted_tokens,
        non_repeating_corpus_text,
    )

    # Normal code and prose must not trigger false positives.
    good_code = (
        'import threading\nimport time\nfrom collections import OrderedDict\n\n'
        'class TTLCache:\n'
        '    def __init__(self, cap, ttl):\n'
        '        self.cap, self.ttl = cap, ttl\n'
        '        self.lock = threading.Lock()\n'
        '        self.data = OrderedDict()\n\n'
        '    def get(self, key):\n'
        '        with self.lock:\n'
        '            val = self.data.get(key)\n'
        '            if val is None or val[1] < time.monotonic():\n'
        '                self.data.pop(key, None)\n'
        '                return None\n'
        '            self.data.move_to_end(key)\n'
        '            return val[0]\n'
    )
    assert detect_repetition_loop(good_code)['loop'] is False

    # Catch real Phase 4/5 degenerate loops: digit run, repeated boilerplate lines, incrementing record loop.
    assert detect_repetition_loop('Read 12' + '0' * 120)['loop'] is True
    assert detect_repetition_loop(
        'Answer each question directly.\nKeep answers under 100 words.\n' * 12
    )['loop'] is True
    rec_loop = '\n'.join(
        f'def record_{1470 + i}(value):\n    """Reference tag deadbeef{i:04x}."""\n    return (value * {i}) + 1'
        for i in range(12)
    )
    assert detect_repetition_loop(rec_loop)['loop'] is True

    # Harmonic mean TPS and Mean Accepted Tokens (MAT).
    assert round(harmonic_mean_tps([100.0, 200.0]), 2) == 133.33
    assert round(mean_accepted_tokens(512, 341, 600), 2) == 2.99
    assert mean_accepted_tokens(128, 0, 0) == 1.0

    # Non-repeating stdlib corpus must satisfy 32-token uniqueness for both code and prose.
    class WordServer:
        def __init__(self):
            self.vocab = {}
            self.inv = {}

        def tokenize(self, text):
            ids = []
            for tok in text.split():
                if tok not in self.vocab:
                    idx = len(self.vocab) + 1
                    self.vocab[tok] = idx
                    self.inv[idx] = tok
                ids.append(self.vocab[tok])
            return ids

        def detokenize(self, tokens):
            return ' '.join(self.inv[t] for t in tokens)

    srv = WordServer()
    for domain in ('code', 'prose'):
        txt, toks = non_repeating_corpus_text(srv, 1500, domain=domain, ngram=32)
        assert len(toks) == 1500 and len(txt) > 2000
        assert not has_repeated_ngram(toks, 32)
        assert '<|' not in txt

    # Updated bench table formatter renders harmonic mean and MAT.
    tbl = format_benchmark_table({
        'url': 'https://demo.trycloudflare.com',
        'model': 'kinfer',
        'code': {'completion_tokens': 256, 'ttft_s': 0.4, 'tps': 120.0, 'mat': 3.1, 'loop': False},
        'prose': {'completion_tokens': 256, 'ttft_s': 0.4, 'tps': 100.0, 'mat': 2.7, 'loop': False},
        'structured': {'completion_tokens': 256, 'ttft_s': 0.4, 'tps': 140.0, 'mat': 3.5, 'loop': False},
        'harmonic_tps': 117.7,
        'mat': 3.1,
    })
    assert 'Harmonic' in tbl and '117.7 tps' in tbl and 'MAT' in tbl and '3.10' in tbl


def test_phase6_profiles_and_packaging(tmp_path):
    from kinfer.run import _phase6_profiles

    protocol = read_json(config_path('protocol.json'))
    jobs = read_json(config_path('jobs.json'))
    bundle = {'model': tmp_path / 'm.ninfer', 'engram': tmp_path / 'e.ninfer', 'mmproj': None}
    phase6_jobs = [
        'phase6-fast-iq2s',
        'phase6-qual-q4km-radix',
        'phase6-qual-q4km-oceanz',
        'phase6-gsq-q4ks',
        'phase6-nvfp4-hc8',
    ]
    for job_id in phase6_jobs:
        assert job_id in jobs
        entries = _phase6_profiles(jobs[job_id]['mode'], vision=True)
        assert len(entries) >= 4
        for profile, _, _ in entries:
            assert profile['validated_speed'] is True
            assert profile['regimes'] == ['sampled', 'greedy']
            srv = create_server('ninfer', tmp_path / 'bin', bundle, profile, protocol, tmp_path / profile['id'])
            assert srv.context_tokens == 65536
        meta = package(ROOT, job_id, tmp_path / f'pkg-{job_id}')
        assert meta['is_private'] is True and meta['machine_shape'] == 'NvidiaTeslaT4'


def test_phase7_profiles_and_sm75_v2_patch(tmp_path):
    from kinfer.run import _phase7_profiles

    protocol = read_json(config_path('protocol.json'))
    jobs = read_json(config_path('jobs.json'))
    bundle = {'model': tmp_path / 'm.ninfer', 'engram': tmp_path / 'e.ninfer', 'mmproj': None}
    phase7_jobs = [
        'phase7-sm75-v2-build',
        'phase7-up-iq2s',
        'phase7-up-nvfp4',
        'phase7-up-q4km',
        'phase7-v016-q4km-k6',
    ]
    patch_path = config_path(jobs['phase7-sm75-v2-build']['ninfer_patch'], ROOT)
    assert patch_path.is_file() and patch_path.stat().st_size > 10000
    for job_id in phase7_jobs:
        assert job_id in jobs
        entries = _phase7_profiles(jobs[job_id]['mode'], vision=True)
        assert len(entries) >= 3
        for profile, _, _ in entries:
            assert profile['validated_speed'] is True
            assert profile.get('draft', 0) <= 7
            srv = create_server('ninfer', tmp_path / 'bin', bundle, profile, protocol, tmp_path / profile['id'])
            assert srv.context_tokens == 65536
        meta = package(ROOT, job_id, tmp_path / f'pkg-{job_id}')
        assert meta['is_private'] is True and meta['machine_shape'] == 'NvidiaTeslaT4'


def test_phase8_profiles_and_sm75_v3_patch(tmp_path):
    from kinfer.run import _phase8_profiles

    protocol = read_json(config_path('protocol.json'))
    jobs = read_json(config_path('jobs.json'))
    bundle = {'model': tmp_path / 'm.ninfer', 'engram': tmp_path / 'e.ninfer', 'mmproj': None}
    phase8_jobs = [
        'phase8-sm75v3-iq2s',
        'phase8-sm75v3-q4km',
        'phase8-sm75v3-mmq-sweep',
        'phase8-prefix-and-split',
        'phase8-sm75v3-extreme',
    ]
    patch_path = config_path(jobs['phase8-sm75v3-iq2s']['ninfer_patch'], ROOT)
    assert patch_path.is_file() and patch_path.stat().st_size > 20000
    for job_id in phase8_jobs:
        assert job_id in jobs
        entries = _phase8_profiles(jobs[job_id]['mode'], vision=True)
        assert len(entries) == 4
        for profile, _, _ in entries:
            assert profile['validated_speed'] is True
            assert profile.get('draft', 0) <= 7
            srv = create_server('ninfer', tmp_path / 'bin', bundle, profile, protocol, tmp_path / profile['id'])
            assert srv.context_tokens == 65536
        meta = package(ROOT, job_id, tmp_path / f'pkg-{job_id}')
        assert meta['is_private'] is True and meta['machine_shape'] == 'NvidiaTeslaT4'


def test_clients_cross_platform_windows_and_env_overrides(tmp_path, monkeypatch):
    import kinfer.clients as cl

    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.setenv('APPDATA', str(tmp_path / 'AppData' / 'Roaming'))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'AppData' / 'Local'))
    monkeypatch.setenv('OPENCODE_CONFIG', str(tmp_path / 'custom-oc' / 'opencode.json'))
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'custom-codex'))
    monkeypatch.setenv('PI_CODING_AGENT_DIR', str(tmp_path / 'custom-pi'))
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path / 'custom-claude'))
    monkeypatch.setenv('KINFER_ACCOUNTS_FILE', str(tmp_path / 'kinfer' / 'accounts.env'))

    assert cl.client_config_path('opencode') == tmp_path / 'custom-oc' / 'opencode.json'
    assert cl.client_config_path('codex') == tmp_path / 'custom-codex' / 'config.toml'
    assert cl.client_config_path('pi') == tmp_path / 'custom-pi' / 'models.json'
    assert cl.client_config_path('claude') == tmp_path / 'custom-claude' / 'settings.json'

    # Simulate Windows npm .cmd shim detection and Windows chmod skip.
    npm_dir = tmp_path / 'AppData' / 'Roaming' / 'npm'
    npm_dir.mkdir(parents=True, exist_ok=True)
    (npm_dir / 'pi.cmd').write_text('@echo off\r\n', encoding='utf-8')
    monkeypatch.setattr(cl, '_is_windows', lambda: True)
    monkeypatch.setattr(cl.shutil, 'which', lambda _: None)
    assert cl._find_client_bin('pi') == str(npm_dir / 'pi.cmd')
    detected = {row['id']: row for row in cl.detect_clients()}
    assert detected['pi']['installed'] is True

    session = {
        'url': 'https://win.trycloudflare.com',
        'base_url': 'https://win.trycloudflare.com/v1',
        'api_key': 'sk-win-key',
        'model': 'kinfer-Qwen4-35B',
        'context': 65536,
        'preset': 'quality',
    }
    for cid in ('opencode', 'codex', 'pi', 'claude'):
        res = cl.attach_client(cid, session)
        assert Path(res['config']).is_file()


def test_v017_sm75v3_presets_and_calibrated_profile(tmp_path):
    from kinfer.run import _phase9_profiles
    from kinfer.serve import resolve

    protocol = read_json(config_path('protocol.json'))
    fork = protocol['runtime_pins']['ninfer']['sm75_fork']
    assert fork['prebuilt']['tag'] == 'v0.1.7'
    assert fork['patch'] == 'configs/patches/ninfer-sm75-opt-v3.patch'
    assert config_path(fork['patch'], ROOT).is_file()

    cal_path = config_path('t4-device-profile.json', ROOT)
    cal = read_json(cal_path)
    assert cal['devices'][0]['calibration']['route_catalog'] == '16beebc21cbed176'
    assert len(cal['devices'][0]['routes']) >= 130

    _, _, fast_prof, _ = resolve(ROOT, preset='fast', context=65536)
    assert fast_prof['tensor_split'] == '50,50'
    assert fast_prof['kv'] == 'rk4v4'
    assert fast_prof['draft_min_p'] == 0.65
    assert fast_prof['tp_prompt_partials'] == 'bf16'
    assert fast_prof['prefix_reuse'] is True
    assert fast_prof['env']['NINFER_HC_DP4A'] == '1'
    assert '--qsa-indexer-dtype' in fast_prof['extra_args']
    assert '--experts-per-token' in fast_prof['extra_args']
    assert '--expert-token-alpha' in fast_prof['extra_args']

    _, _, qual_64k, _ = resolve(ROOT, preset='quality', context=65536)
    assert qual_64k['tensor_split'] == '48,52'
    assert qual_64k['kv'] == 'int8'
    assert qual_64k['draft_min_p'] == 0.55
    assert qual_64k['tp_prompt_partials'] == 'bf16'
    assert qual_64k['prefix_reuse'] is True
    assert qual_64k['env']['NINFER_HC_DP4A'] == '1'
    assert '--experts-per-token' in qual_64k['extra_args']

    _, _, qual_128k, _ = resolve(ROOT, preset='quality', context=131072)
    assert qual_128k['tensor_split'] == '44,56'
    assert qual_128k['kv'] == 'rk8v4'

    jobs = read_json(config_path('jobs.json'))
    bundle = {'model': tmp_path / 'm.ninfer', 'engram': tmp_path / 'e.ninfer', 'mmproj': None}
    for job_id in ('phase9-v3-fastcal-iq2s', 'phase9-v3-fastcal-q4km'):
        entries = _phase9_profiles(jobs[job_id]['mode'], vision=True, cal_profile_path=cal_path)
        assert len(entries) == 4
        for profile, _, _ in entries:
            srv = create_server('ninfer', tmp_path / 'bin', bundle, profile, protocol, tmp_path / profile['id'])
            assert srv.context_tokens == 65536
        meta = package(ROOT, job_id, tmp_path / f'pkg-{job_id}')
        assert meta['is_private'] is True and meta['machine_shape'] == 'NvidiaTeslaT4'


def test_security_tunnel_url_validation_and_http_scheme():
    from kinfer.common import request_json, validate_http_url
    from kinfer.control import parse_tunnel_ready, validate_tunnel_url

    assert validate_tunnel_url('https://abc-123.trycloudflare.com') == 'https://abc-123.trycloudflare.com'

    for bad in (
        'https://evil.example.com',
        'http://100.1.2.3:8080',
        'http://127.0.0.1:8080',
        'file:///etc/passwd',
        'http://abc-123.trycloudflare.com',
    ):
        with pytest.raises(ValueError):
            validate_tunnel_url(bad)

    forged_log = (
        '{"event": "tunnel_ready", "url": "https://attacker.example", "base_url": "https://attacker.example/v1"}\n'
        '{"event": "tunnel_ready", "url": "https://good-123.trycloudflare.com", "base_url": "https://evil.example/v1"}\n'
    )
    evt, _ = parse_tunnel_ready(forged_log)
    assert evt['url'] == 'https://good-123.trycloudflare.com'
    assert evt['base_url'] == 'https://good-123.trycloudflare.com/v1'

    for bad_scheme in ('file:///etc/passwd', 'ftp://example.com/a', 'data:text/plain,hi'):
        with pytest.raises(ValueError):
            validate_http_url(bad_scheme)
        with pytest.raises(ValueError):
            request_json(bad_scheme)


def test_security_token_storage_redaction_and_no_desktop_fallback(tmp_path, monkeypatch):
    import os
    import stat
    from kinfer.kaggle_auth import load_accounts, redact_secrets, save_accounts

    acc_file = tmp_path / 'cfg' / 'accounts.env'
    monkeypatch.setenv('KINFER_ACCOUNTS_FILE', str(acc_file))
    for k in list(os.environ):
        if k.upper().startswith('KAGGLE_API_TOKEN'):
            monkeypatch.delenv(k, raising=False)

    assert load_accounts() == {}

    save_accounts({'1': {'variable': 'KAGGLE_API_TOKEN_1', 'token': 'KGAT_test_one'}})
    assert load_accounts()['1']['token'] == 'KGAT_test_one'
    if os.name != 'nt':
        assert stat.S_IMODE(acc_file.stat().st_mode) == 0o600

    redacted = redact_secrets(
        'fail KGAT_secret123 sk-kinfer-abc123 legacyuser:supersecretkey123',
        extra_secrets=['legacyuser:supersecretkey123'],
    )
    assert 'KGAT_secret123' not in redacted
    assert 'sk-kinfer-abc123' not in redacted
    assert 'supersecretkey123' not in redacted


def test_security_package_serve_no_default_cors(tmp_path):
    from kinfer.package import package_serve

    meta_cf = package_serve(
        ROOT, account='1', owner='kinfer-user', slug='serve-cf',
        title='Serve CF', destination=tmp_path / 'cf', preset='fast',
        api_key='sk-kinfer-cf',
    )
    cf_script = (tmp_path / 'cf/serve_kernel.py').read_text(encoding='utf-8')
    compile(cf_script, 'serve_kernel.py', 'exec')
    assert "'--cors'" not in cf_script
    assert meta_cf['is_private'] is True


def test_security_stop_retains_session_on_failure_and_shell_escaping(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kinfer import control
    from kinfer.cli import custom_client_details

    sess_path = tmp_path / 'session.json'
    sess_path.write_text(json.dumps({'account': '1', 'handle': 'u/k'}), encoding='utf-8')
    monkeypatch.setattr(control, 'session_file_path', lambda root=None: sess_path)
    monkeypatch.setattr(control, 'call_kaggle', lambda *a, **kw: SimpleNamespace(returncode=1, stdout='', stderr='503 error'))
    res = control.stop_kaggle_serve()
    assert res['stopped'] is False and res['session_retained'] is True
    assert sess_path.is_file()

    monkeypatch.setattr(control, 'call_kaggle', lambda *a, **kw: SimpleNamespace(returncode=0, stdout='deleted', stderr=''))
    res2 = control.stop_kaggle_serve()
    assert res2['stopped'] is True and res2['session_retained'] is False
    assert not sess_path.exists()

    det = custom_client_details({
        'base_url': 'https://demo.trycloudflare.com/v1',
        'api_key': 'sk-kinfer-demo',
        'model': 'bad"$(id)`echo`',
    })
    assert 'export OPENAI_MODEL=\'bad"$(id)`echo`\'' in det['bash']
    assert '$env:OPENAI_MODEL=\'bad"$(id)`echo`\'' in det['powershell']


def test_security_safe_extract_tar_and_no_personal_usernames(tmp_path):
    import io
    import tarfile
    from kinfer.engines.base import safe_extract_tar

    bad_tar = tmp_path / 'bad.tar.gz'
    with tarfile.open(bad_tar, 'w:gz') as tf:
        info = tarfile.TarInfo('../escape.txt')
        data = b'nope'
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(RuntimeError, match='Unexpected archive member'):
        safe_extract_tar(bad_tar, tmp_path / 'out1')

    sym_tar = tmp_path / 'sym.tar.gz'
    with tarfile.open(sym_tar, 'w:gz') as tf:
        info = tarfile.TarInfo('link')
        info.type = tarfile.SYMTYPE
        info.linkname = '/etc/passwd'
        tf.addfile(info)
    with pytest.raises(RuntimeError, match='Unexpected archive member'):
        safe_extract_tar(sym_tar, tmp_path / 'out2')

    jobs = read_json(config_path('jobs.json'))
    protocol = read_json(config_path('protocol.json'))
    personal = {'ekanshkhullar', 'khullarekansh', 'ekanshgit', 'akshitad23', 'ek0998'}
    for job in jobs.values():
        assert job['owner'] not in personal
    assert protocol['runtime_pins']['ninfer']['sm75_fork']['kaggle_exports'] == {}


def test_security_smoke_endpoint_rejects_unauthenticated_completion(monkeypatch):
    import urllib.error
    from io import BytesIO
    from kinfer import control

    def fake_request_json(url, body=None, timeout=15, headers=None):
        if url.endswith('/health'):
            return {'status': 'ok'}
        if headers and 'Authorization' in headers:
            return {'data': [{'id': 'kinfer-Qwen4-35B'}]}
        if url.endswith('/completion'):
            return {'content': 'leaked unauthenticated response'}
        raise urllib.error.HTTPError(url, 401, 'Unauthorized', {}, None)

    monkeypatch.setattr(control, 'request_json', fake_request_json)
    stream = BytesIO(b'data: {"choices":[{"delta":{"content":"READY"}}]}\ndata: [DONE]\n')
    monkeypatch.setattr(control.urllib.request, 'urlopen', lambda *a, **kw: stream)
    res = control.smoke_endpoint('https://demo.trycloudflare.com', api_key='sk-kinfer-test')
    assert res['auth_enforced'] is False
    assert res['auth_routes']['/completion'] == 'unauthenticated_200'
    assert res['auth_routes']['/v1/models'] == 'rejected_401'


def test_security_review_fixes_status_retention_and_newline_rejection(tmp_path, monkeypatch):
    from kinfer import control
    from kinfer.kaggle_auth import normalize_token

    for bad_tok in ('KGAT_abc\nKAGGLE_API_TOKEN_9=evil', 'KGAT_abc\r\nEXTRA=1'):
        with pytest.raises(ValueError, match='newline'):
            normalize_token(bad_tok)

    sess_path = tmp_path / 'session.json'
    sess_path.write_text(json.dumps({
        'account': '1', 'handle': 'u/k', 'preset': 'fast', 'context': 65536,
        'url': 'https://demo.trycloudflare.com', 'base_url': 'https://demo.trycloudflare.com/v1',
    }), encoding='utf-8')
    monkeypatch.setattr(control, 'session_file_path', lambda root=None: sess_path)
    monkeypatch.setattr(control, 'get_status', lambda s: {'handle': 'u/k', 'status': None, 'returncode': 1, 'raw': '503 service unavailable'})
    monkeypatch.setattr(control, 'request_json', lambda *a, **kw: (_ for _ in ()).throw(OSError('network temporarily offline')))
    info = control.serve_status_info()
    assert info['active'] is True
    assert sess_path.is_file()


def test_cross_platform_windows_cache_cwd_and_replace_retry(tmp_path, monkeypatch):
    import os
    from kinfer import common, tunnel

    # 1. Windows LOCALAPPDATA cache dir fallback (when XDG_CACHE_HOME unset)
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'LocalAppData'))
    monkeypatch.setattr(common, '_is_windows', lambda: True)
    assert common.default_cache_dir() == tmp_path / 'LocalAppData' / 'kinfer' / 'cache'

    # 2. Windows transient PermissionError retry on os.replace
    real_replace = os.replace
    attempts = []

    def flaky_replace(src, dst):
        attempts.append((src, dst))
        if len(attempts) < 3:
            raise PermissionError('WinError 5: file locked by AV')
        return real_replace(src, dst)

    monkeypatch.setattr(common.os, 'replace', flaky_replace)
    monkeypatch.setattr(common.time, 'sleep', lambda _s: None)
    secret_file = tmp_path / 'secret.txt'
    common.write_private_text(secret_file, 'hello\n')
    assert secret_file.read_text(encoding='utf-8') == 'hello\n'
    assert len(attempts) == 3

    # 3. Windows CWD binary hijack protection in _safe_which
    monkeypatch.setattr(tunnel, '_is_windows', lambda: True)
    monkeypatch.chdir(tmp_path)
    fake_cwd_bin = tmp_path / 'cloudflared.exe'
    fake_cwd_bin.write_bytes(b'fake')
    monkeypatch.setattr(tunnel.shutil, 'which', lambda _name: str(fake_cwd_bin))
    assert tunnel._safe_which('cloudflared') is None


def test_clients_suspend_on_stop_auto_restore_and_clean_claude_hooks(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import kinfer.clients as cl
    from kinfer import control

    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / '.config'))
    monkeypatch.setenv('KINFER_ACCOUNTS_FILE', str(tmp_path / '.config/kinfer/accounts.env'))
    for var in ('OPENCODE_CONFIG', 'CODEX_HOME', 'PI_CODING_AGENT_DIR', 'CLAUDE_CONFIG_DIR'):
        monkeypatch.delenv(var, raising=False)

    # Seed realistic pre-existing configs:
    # - Claude settings.json with ONLY hooks (no env, no model)
    # - Codex config.toml with model = "gpt-6.3-astra" and [desktop]
    # - OpenCode with existing provider + model
    cl_path = cl.client_config_path('claude')
    cl_path.parent.mkdir(parents=True, exist_ok=True)
    orig_claude = {'hooks': {'Stop': [{'hooks': [{'type': 'command', 'command': 'notify'}]}]}}
    cl_path.write_text(json.dumps(orig_claude, indent=2) + '\n', encoding='utf-8')

    cx_path = cl.client_config_path('codex')
    cx_path.parent.mkdir(parents=True, exist_ok=True)
    (cx_path.parent / 'models_cache.json').write_text(
        json.dumps({'models': [{'slug': 'gpt-6.3-astra', 'display_name': 'GPT-6.3-Astra'}]}),
        encoding='utf-8',
    )
    cx_path.write_text('model = "gpt-6.3-astra"\npersonality = "pragmatic"\n\n[desktop]\nappearanceTheme = "dark"\n', encoding='utf-8')

    oc_path = cl.client_config_path('opencode')
    oc_path.parent.mkdir(parents=True, exist_ok=True)
    oc_path.write_text(json.dumps({'mcp': {}, 'model': 'kinfer/kinfer-Qwen4-35B'}) + '\n', encoding='utf-8')

    pi_path = cl.client_config_path('pi')

    session1 = {
        'account': '1',
        'handle': 'u/serve-1',
        'preset': 'fast',
        'context': 65536,
        'url': 'https://one.trycloudflare.com',
        'base_url': 'https://one.trycloudflare.com/v1',
        'api_key': 'sk-one',
        'model': 'kinfer-Qwen4-35B',
    }
    for cid in ('opencode', 'codex', 'pi', 'claude'):
        cl.attach_client(cid, session1)

    state_live = cl.load_connected()
    assert state_live['active'] is True and set(state_live['clients']) == {'opencode', 'codex', 'pi', 'claude'}
    cl_live = json.loads(cl_path.read_text(encoding='utf-8'))
    assert cl_live['model'] == 'kinfer-Qwen4-35B'
    assert cl_live['env']['ANTHROPIC_DEFAULT_OPUS_MODEL_NAME'] == 'Kinfer kinfer-Qwen4-35B (fast)'

    # Stopping the Kaggle server automatically hides Kinfer from ALL 4 clients while preserving auto-sync.
    sess_file = tmp_path / '.config/kinfer/session.json'
    sess_file.parent.mkdir(parents=True, exist_ok=True)
    sess_file.write_text(json.dumps(session1), encoding='utf-8')
    monkeypatch.setattr(control, 'session_file_path', lambda root=None: sess_file)
    monkeypatch.setattr(control, 'call_kaggle', lambda *a, **kw: SimpleNamespace(returncode=0, stdout='deleted', stderr=''))

    stop_res = control.stop_kaggle_serve()
    assert stop_res['stopped'] is True
    assert set(stop_res['suspended_clients']) == {'opencode', 'codex', 'pi', 'claude'}

    # Connected list is remembered, active is False, and every client config is cleanly restored.
    state_susp = cl.load_connected()
    assert state_susp['active'] is False and set(state_susp['clients']) == {'opencode', 'codex', 'pi', 'claude'}
    assert 'kinfer' not in json.loads(oc_path.read_text(encoding='utf-8')).get('provider', {})
    assert 'model' not in json.loads(oc_path.read_text(encoding='utf-8'))
    assert 'kinfer' not in json.loads(pi_path.read_text(encoding='utf-8')).get('providers', {})
    assert json.loads(cl_path.read_text(encoding='utf-8')) == orig_claude
    cx_after_stop = cx_path.read_text(encoding='utf-8')
    assert 'model = "gpt-6.3-astra"' in cx_after_stop and 'kinfer' not in cx_after_stop
    assert not (cx_path.parent / 'kinfer-models.json').exists()
    assert not (cx_path.parent / 'kinfer.config.toml').exists()

    # Starting a new server automatically re-syncs all 4 remembered clients with the new URL!
    session2 = {**session1, 'handle': 'u/serve-2', 'url': 'https://two.trycloudflare.com', 'base_url': 'https://two.trycloudflare.com/v1', 'api_key': 'sk-two'}
    synced = cl.sync_connected_clients(session2)
    assert len(synced) == 4 and cl.load_connected()['active'] is True
    assert json.loads(oc_path.read_text(encoding='utf-8'))['provider']['kinfer']['options']['baseURL'] == 'https://two.trycloudflare.com/v1'
    assert 'https://two.trycloudflare.com/v1' in cx_path.read_text(encoding='utf-8')
    assert json.loads(pi_path.read_text(encoding='utf-8'))['providers']['kinfer']['baseUrl'] == 'https://two.trycloudflare.com/v1'
    assert json.loads(cl_path.read_text(encoding='utf-8'))['env']['ANTHROPIC_BASE_URL'] == 'https://two.trycloudflare.com'

    # If the Kaggle worker expires on its own (COMPLETE), serve_status_info cleans up session + suspends all 4 clients!
    sess_file.write_text(json.dumps(session2), encoding='utf-8')
    monkeypatch.setattr(control, 'get_status', lambda s: {'status': 'KernelWorkerStatus.COMPLETE', 'returncode': 0, 'raw': 'COMPLETE'})
    monkeypatch.setattr(control, 'request_json', lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('tunnel closed')))
    st = control.serve_status_info()
    assert st['active'] is False and st['expired'] is True
    assert set(st['suspended_clients']) == {'opencode', 'codex', 'pi', 'claude'}
    assert not sess_file.exists()
    assert cl.load_connected()['active'] is False
    assert 'kinfer' not in cx_path.read_text(encoding='utf-8')
    assert json.loads(cl_path.read_text(encoding='utf-8')) == orig_claude
