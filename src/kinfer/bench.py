"""Quick live Code + Prose TPS benchmark against a running Kinfer OpenAI-compatible server."""
from . import __version__
import json
import time
import urllib.request

from .common import DEFAULT_SERVED_MODEL_NAME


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
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    req = urllib.request.Request(
        base + '/v1/chat/completions',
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
            if delta.get('content') or delta.get('reasoning_content'):
                now = time.monotonic()
                if first_token_at is None:
                    first_token_at = now
                last_token_at = now
                chunks += 1

    ended = time.monotonic()
    ttft_s = (first_token_at - started) if first_token_at is not None else (ended - started)
    decode_s = max(1e-6, (last_token_at or ended) - (first_token_at or started))
    tokens = usage_completion if (usage_completion is not None and usage_completion > 0) else chunks

    # Prefer server-reported predicted_per_second when available, else end-to-end streaming decode TPS.
    server_tps = None
    if isinstance(timings, dict) and timings.get('predicted_per_second'):
        server_tps = float(timings['predicted_per_second'])
    stream_tps = (max(0, tokens - 1) / decode_s) if tokens > 1 else (tokens / max(1e-6, ended - started))
    tps = server_tps if server_tps is not None else stream_tps

    return {
        'prompt_tokens': usage_prompt,
        'completion_tokens': tokens,
        'ttft_s': round(ttft_s, 3),
        'decode_s': round(decode_s, 3),
        'tps': round(tps, 1),
        'stream_tps': round(stream_tps, 1),
        'server_tps': round(server_tps, 1) if server_tps is not None else None,
    }


def quick_benchmark(base_url, api_key=None, model=DEFAULT_SERVED_MODEL_NAME, max_tokens=256, timeout=180):
    """Run quick Code and Prose streaming benchmarks and return structured TPS metrics."""
    results = {}
    for label, prompt in QUICK_PROMPTS:
        results[label] = _run_stream_prompt(
            base_url, api_key, model, prompt, max_tokens=max_tokens, timeout=timeout,
        )
    code_tps = results['code']['tps']
    prose_tps = results['prose']['tps']
    median_tps = round((code_tps + prose_tps) / 2.0, 1)
    return {
        'url': base_url,
        'model': model,
        'max_tokens': int(max_tokens),
        'code': results['code'],
        'prose': results['prose'],
        'code_tps': code_tps,
        'prose_tps': prose_tps,
        'median_tps': median_tps,
    }


def format_benchmark_table(report):
    from .ui import ACCENT, DIM, ICE, paint, table

    rows = [
        [name.capitalize(), str(report[name]['completion_tokens']),
         f"{report[name]['ttft_s']:.2f}s", f"{report[name]['tps']:.1f} t/s"]
        for name in ('code', 'prose')
    ]
    rows.append(['Median', '', '', f"{report['median_tps']:.1f} t/s"])
    title = f"{paint('Benchmark', ACCENT, True)} {paint(report['model'], ICE)} {paint('@ ' + report['url'], DIM)}"
    return title + '\n' + table(['Workload', 'Tokens', 'TTFT', 'Decode TPS'], rows, emphasize_last=True)
