"""Quick live Code + Prose + Structured TPS benchmark against a running Kinfer OpenAI-compatible server."""
from . import __version__
import json
import time
import urllib.request

from .common import DEFAULT_SERVED_MODEL_NAME, validate_http_url
from .measure import detect_repetition_loop, harmonic_mean_tps, mean_accepted_tokens


QUICK_PROMPTS = [
    (
        'code',
        'Write a complete, self-contained Python implementation of a thread-safe LRU cache with TTL expiration, '
        'using only the standard library, plus 5 unit tests covering eviction, expiration, and concurrent updates. '
        'Output only clean Python code without extra commentary.',
    ),
    (
        'prose',
        'Explain how speculative decoding with a parallel block drafter accelerates memory-bandwidth-bound LLM '
        'inference on dual GPUs, covering draft verification, acceptance probability thresholds, KV cache '
        'quantization tradeoffs, and tensor parallel communication overhead in clear technical prose.',
    ),
    (
        'structured',
        'Convert these incident notes into one valid JSON object with keys "incident_id", "severity", '
        '"root_causes", "timeline", and "action_items" (each with "owner", "priority", "task"). Output JSON only.\n'
        'INC-2026-418 SEV2: deploy v4.12 raised max_idle_conns from 16 to 128 across 40 pods, saturating '
        'Postgres max_connections=4000 (18.4% checkout 503s for 15m) after a fallback flag bypassed PgBouncer; '
        'rollback restored service. Follow-ups: CI DSN check (Platform P0), 75% alert (SRE P1), cap pool 20 (Backend P1).',
    ),
]


def _run_stream_prompt(base_url, api_key, model, prompt, max_tokens=256, timeout=180):
    base = base_url.rstrip('/')
    if base.endswith('/v1'):
        base = base[:-3]
    headers = {'Content-Type': 'application/json', 'User-Agent': f'kinfer/{__version__}'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    body = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': int(max_tokens),
        'temperature': 0.0,
        'cache_prompt': False,
        'stream': True,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'},
    }
    req = urllib.request.Request(
        validate_http_url(base + '/v1/chat/completions'),
        data=json.dumps(body).encode(),
        headers=headers,
    )
    started = time.monotonic()
    first_token_at = None
    last_token_at = None
    chunks = 0
    usage_completion = None
    usage_prompt = None
    timings = None
    text_parts = []

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            try:
                evt = json.loads(payload)
            except Exception:
                continue
            if isinstance(evt.get('usage'), dict):
                if evt['usage'].get('completion_tokens') is not None:
                    usage_completion = int(evt['usage']['completion_tokens'])
                if evt['usage'].get('prompt_tokens') is not None:
                    usage_prompt = int(evt['usage']['prompt_tokens'])
            if isinstance(evt.get('timings'), dict):
                timings = evt['timings']
            delta = ((evt.get('choices') or [{}])[0]).get('delta') or {}
            piece = delta.get('content') or delta.get('reasoning_content')
            if piece:
                now = time.monotonic()
                if first_token_at is None:
                    first_token_at = now
                last_token_at = now
                chunks += 1
                text_parts.append(piece)

    ended = time.monotonic()
    ttft_s = (first_token_at - started) if first_token_at is not None else (ended - started)
    decode_s = max(1e-6, (last_token_at or ended) - (first_token_at or started))
    tokens = usage_completion if (usage_completion is not None and usage_completion > 0) else chunks

    # Prefer server-reported predicted_per_second when available, else end-to-end streaming decode TPS.
    server_tps = None
    draft_n = None
    draft_acc = None
    if isinstance(timings, dict):
        if timings.get('predicted_per_second'):
            server_tps = float(timings['predicted_per_second'])
        draft_n = timings.get('draft_n')
        draft_acc = timings.get('draft_n_accepted')
    stream_tps = (max(0, tokens - 1) / decode_s) if tokens > 1 else (tokens / max(1e-6, ended - started))
    tps = server_tps if server_tps is not None else stream_tps
    mat = mean_accepted_tokens(tokens, draft_acc, draft_n) if draft_acc is not None else None
    loop_info = detect_repetition_loop(''.join(text_parts))

    return {
        'prompt_tokens': usage_prompt,
        'completion_tokens': tokens,
        'ttft_s': round(ttft_s, 3),
        'decode_s': round(decode_s, 3),
        'tps': round(tps, 1),
        'stream_tps': round(stream_tps, 1),
        'server_tps': round(server_tps, 1) if server_tps is not None else None,
        'mat': round(mat, 2) if mat is not None else None,
        'loop': loop_info['loop'],
        'loop_reason': loop_info['reason'],
    }


def quick_benchmark(base_url, api_key=None, model=DEFAULT_SERVED_MODEL_NAME, max_tokens=256, timeout=180):
    """Run quick Code, Prose, and Structured streaming benchmarks and return harmonic TPS metrics."""
    results = {}
    for label, prompt in QUICK_PROMPTS:
        results[label] = _run_stream_prompt(
            base_url, api_key, model, prompt, max_tokens=max_tokens, timeout=timeout,
        )
    valid_tps = [r['tps'] for r in results.values() if not r.get('loop')]
    harm = harmonic_mean_tps(valid_tps)
    harmonic_tps = round(harm, 1) if harm is not None else 0.0
    mats = [r['mat'] for r in results.values() if r.get('mat') is not None and not r.get('loop')]
    avg_mat = round(sum(mats) / len(mats), 2) if mats else None
    return {
        'url': base_url,
        'model': model,
        'max_tokens': int(max_tokens),
        'code': results['code'],
        'prose': results['prose'],
        'structured': results['structured'],
        'code_tps': results['code']['tps'],
        'prose_tps': results['prose']['tps'],
        'structured_tps': results['structured']['tps'],
        'harmonic_tps': harmonic_tps,
        'median_tps': harmonic_tps,
        'mat': avg_mat,
        'loop_count': sum(1 for r in results.values() if r.get('loop')),
    }


def format_benchmark_table(report):
    from .ui import ACCENT, DIM, ICE, paint, table

    workloads = [name for name in ('code', 'prose', 'structured') if name in report]
    has_mat = any(report[name].get('mat') is not None for name in workloads)
    rows = []
    for name in workloads:
        item = report[name]
        tps_cell = f"{item['tps']:.1f} tps" + (' [LOOP]' if item.get('loop') else '')
        row = [name.capitalize(), str(item['completion_tokens']), f"{item['ttft_s']:.2f}s", tps_cell]
        if has_mat:
            row.append(f"{item['mat']:.2f}" if item.get('mat') is not None else '-')
        rows.append(row)
    agg_label = 'Harmonic' if 'harmonic_tps' in report else 'Median'
    agg_tps = report.get('harmonic_tps', report.get('median_tps', 0.0))
    summary_row = [agg_label, '', '', f"{agg_tps:.1f} tps"]
    if has_mat:
        summary_row.append(f"{report['mat']:.2f}" if report.get('mat') is not None else '-')
    rows.append(summary_row)
    headers = ['Workload', 'Tokens', 'TTFT', 'Decode TPS'] + (['MAT'] if has_mat else [])
    title = f"{paint('Benchmark', ACCENT, True)} {paint(report['model'], ICE)} {paint('@ ' + report['url'], DIM)}"
    return title + '\n' + table(headers, rows, emphasize_last=True)
