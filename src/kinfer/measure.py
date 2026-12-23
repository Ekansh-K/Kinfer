"""Streaming throughput benchmarks, synthetic multimodal vision check, and 64K retrieval."""
import ast
import base64
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import re
import statistics
import struct
import time
import urllib.request
import zlib

from .common import DEFAULT_SERVED_MODEL_NAME, absolute_deadline, append_json, event, final_answer, write_json


def harmonic_mean_tps(values):
    """Return the harmonic mean of positive throughput rates, or None if empty."""
    pos = [float(v) for v in values if v is not None and float(v) > 0.0]
    if not pos:
        return None
    return len(pos) / sum(1.0 / v for v in pos)


def mean_accepted_tokens(predicted_n, draft_n_accepted, draft_n=None):
    """Return mean tokens emitted per target verification step (MAT / tau)."""
    if predicted_n is None or predicted_n <= 0:
        return None
    if draft_n is not None and draft_n <= 0 and not draft_n_accepted:
        return 1.0
    if draft_n_accepted is None:
        return None
    steps = max(1, int(predicted_n) - int(draft_n_accepted))
    return float(predicted_n) / steps


def detect_repetition_loop(text, min_len=96):
    """Detect degenerate repetition loops (digit runs, repeated boilerplate lines, or trailing periods)."""
    if not text or len(text) < min_len:
        return {'loop': False, 'reason': None}

    # 1. Long run of a single character (e.g. '00000000000...' in Read 1200000...).
    run = re.search(r'([^\s\-=_*#~─━═])\1{31,}', text)
    if run:
        return {'loop': True, 'reason': f'char_run:{run.group(1)!r}x{len(run.group(0))}'}
    div_run = re.search(r'([\-=_*#~─━═])\1{127,}', text)
    if div_run:
        return {'loop': True, 'reason': f'divider_run:{div_run.group(1)!r}x{len(div_run.group(0))}'}

    # 2. Trailing periodic loop (exact period repeating >= 3 consecutive times at the end).
    tail = text[-1200:]
    max_p = min(200, len(tail) // 3)
    for period in range(16, max_p + 1):
        chunk = tail[-period:]
        if not chunk.strip():
            continue
        if tail.endswith(chunk * 3):
            return {'loop': True, 'reason': f'trailing_period:{period}'}

    # 3. Repeated verbatim lines (>= 24 chars, >= 5 occurrences and >= 30% of non-empty lines).
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 10:
        long_lines = [ln for ln in lines if len(ln) >= 24]
        if long_lines:
            top_line, top_count = Counter(long_lines).most_common(1)[0]
            if top_count >= 5 and (top_count / len(lines)) >= 0.30:
                return {'loop': True, 'reason': f'repeated_line:x{top_count}'}

        # 4. Digit-normalized 2-line template loop (catches 'def record_1478...' / 'Record 1700...').
        norm_lines = [re.sub(r'[0-9a-fA-F]{8,}', '<HEX>', re.sub(r'\d+', '<N>', ln)) for ln in lines]
        pairs = [
            f'{norm_lines[i]}\n{norm_lines[i + 1]}'
            for i in range(len(norm_lines) - 1)
            if len(norm_lines[i]) + len(norm_lines[i + 1]) >= 40
        ]
        if pairs:
            _, pair_count = Counter(pairs).most_common(1)[0]
            if pair_count >= 5 and (pair_count * 2 / len(lines)) >= 0.40:
                return {'loop': True, 'reason': f'repeated_template_pair:x{pair_count}'}

    # 5. High-frequency 32-char window repetition (excluding whitespace/dividers).
    windows = Counter()
    for i in range(0, len(text) - 32 + 1, 8):
        w = text[i:i + 32]
        stripped = w.strip(' \t\r\n-=*#_~')
        if len(stripped) < 16:
            continue
        windows[w] += 1
        if windows[w] >= 8:
            return {'loop': True, 'reason': f'repeated_window32:x{windows[w]}'}

    return {'loop': False, 'reason': None}


def has_repeated_ngram(tokens, n=32):
    """Return True if any contiguous n-token sequence appears more than once."""
    if len(tokens) < n:
        return False
    seen = set()
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i:i + n])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def _stdlib_corpus_segments(domain='code'):
    """Yield deterministic, real Python stdlib source modules or technical docstrings."""
    root = Path(inspect.__file__).resolve().parent
    skip = {'__pycache__', 'test', 'tests', 'idlelib', 'tkinter', 'turtledemo', 'ensurepip', 'lib2to3'}
    for path in sorted(root.rglob('*.py')):
        rel = path.relative_to(root)
        if set(rel.parts) & skip:
            continue
        try:
            text = path.read_text(encoding='utf-8', errors='ignore')
        except OSError:
            continue
        if not text.strip():
            continue
        text = text.replace('<|', '< |')
        if domain == 'code':
            # Split long modules into ~120-line chunks so deduplication drops only local duplicates.
            lines = text.splitlines()
            for start in range(0, len(lines), 120):
                chunk = '\n'.join(lines[start:start + 120]).strip()
                if len(chunk) >= 120:
                    yield f'# File: {rel.as_posix()} (lines {start + 1}-{min(len(lines), start + 120)})\n{chunk}\n\n'
        else:
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            docs = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc = ast.get_docstring(node)
                    if doc and len(doc.strip()) >= 48:
                        name = getattr(node, 'name', rel.stem)
                        docs.append(f'### {rel.as_posix()} :: {name}\n{doc.strip()}\n')
            if docs:
                yield '\n'.join(docs) + '\n'


def non_repeating_corpus_text(server, target_tokens, domain='code', ngram=32):
    """Build realistic non-repeating text of ~target_tokens with zero repeated 32-token n-grams."""
    if target_tokens <= 0:
        return '', []
    chosen_tokens = []
    seen_ngrams = set()
    for seg in _stdlib_corpus_segments(domain=domain):
        seg_tokens = server.tokenize(seg)
        if not seg_tokens:
            continue
        # Verify both internal uniqueness and boundary uniqueness against the tail of chosen_tokens.
        tail = chosen_tokens[-(ngram - 1):] if ngram > 1 else []
        combined = tail + seg_tokens
        new_grams = []
        duplicate = False
        local_seen = set()
        if len(combined) >= ngram:
            for i in range(len(combined) - ngram + 1):
                gram = tuple(combined[i:i + ngram])
                if gram in seen_ngrams or gram in local_seen:
                    duplicate = True
                    break
                local_seen.add(gram)
                new_grams.append(gram)
        if duplicate:
            continue
        chosen_tokens.extend(seg_tokens)
        seen_ngrams.update(new_grams)
        if len(chosen_tokens) >= target_tokens:
            break
    if len(chosen_tokens) < target_tokens:
        raise RuntimeError(
            f'Insufficient unique {domain} corpus tokens: got {len(chosen_tokens)}, need {target_tokens}'
        )
    trimmed = chosen_tokens[:target_tokens]
    return server.detokenize(trimmed), trimmed


def stream_request(base, endpoint, body, timeout=1800, on_first_token=None):
    body = {**body, 'stream': True}
    started_epoch_ns = time.time_ns()
    started = time.perf_counter()
    first_token = first_answer = None
    content, reasoning, events, tokens = [], [], [], []
    req = urllib.request.Request(
        base + endpoint,
        json.dumps(body).encode(),
        {'Content-Type': 'application/json'},
    )
    with absolute_deadline(timeout, 'stream request'), urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            if not raw.startswith(b'data: '):
                continue
            data = raw[6:].strip()
            if data == b'[DONE]':
                break
            item = json.loads(data)
            elapsed = time.perf_counter() - started
            if endpoint == '/completion':
                text, thought = item.get('content', ''), ''
                tokens.extend(item.get('tokens') or [])
            else:
                choices = item.get('choices') or []
                delta = choices[0].get('delta', {}) if choices else {}
                text = delta.get('content') or ''
                thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
            if (text or thought) and first_token is None:
                first_token = elapsed
                if on_first_token:
                    on_first_token()
            if text and first_answer is None:
                first_answer = elapsed
            content.append(text)
            reasoning.append(thought)
            if (item.get('timings') or item.get('usage') or item.get('stop')
                    or any(c.get('finish_reason') for c in item.get('choices', []))):
                events.append(item)
    return {
        'content': ''.join(content),
        'reasoning_content': ''.join(reasoning),
        'output_tokens': tokens,
        'started_epoch_ns': started_epoch_ns,
        'first_token_epoch_ns': (started_epoch_ns + int(first_token * 1e9)) if first_token is not None else None,
        'elapsed_seconds': time.perf_counter() - started,
        'first_token_seconds': first_token,
        'first_answer_seconds': first_answer,
        'metadata': events,
    }


def response_metadata(response):
    timings, usage, finish = {}, {}, None
    for item in response.get('metadata', []):
        timings.update(item.get('timings') or {})
        usage.update(item.get('usage') or {})
        choices = item.get('choices') or []
        if choices and choices[0].get('finish_reason'):
            finish = choices[0]['finish_reason']
        if item.get('stop_type'):
            finish = item['stop_type']
    return timings, usage, finish


def make_vision_test_png():
    """Generate a deterministic 384x256 RGB PNG with 3 red squares on the left and 1 blue square on the right."""
    width, height = 384, 256
    rows = []
    for y in range(height):
        row = bytearray([0])  # PNG filter byte 0 (None)
        for x in range(width):
            r, g, b = 255, 255, 255
            # Three bright red squares on the left half
            if 32 <= x < 88 and (24 <= y < 80 or 100 <= y < 156 or 176 <= y < 232):
                r, g, b = 220, 20, 20
            # One bright blue square on the right half
            elif 240 <= x < 336 and 80 <= y < 176:
                r, g, b = 20, 60, 220
            row.extend((r, g, b))
        rows.append(bytes(row))

    def chunk(tag, payload):
        return (struct.pack('!I', len(payload)) + tag + payload
                + struct.pack('!I', zlib.crc32(tag + payload) & 0xffffffff))

    ihdr = struct.pack('!IIBBBBB', width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b''.join(rows), level=6)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', idat) + chunk(b'IEND', b'')


def vision_smoke(server, protocol, directory):
    """Verify multimodal image input works end-to-end and record latency and accuracy."""
    png = make_vision_test_png()
    b64 = base64.b64encode(png).decode('ascii')
    body = {
        'model': DEFAULT_SERVED_MODEL_NAME,
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}},
                {'type': 'text',
                 'text': 'Count the red squares and blue squares in this image. '
                         'Reply in one short sentence stating both counts and which side each color is on.'},
            ],
        }],
        'max_tokens': 128,
        'temperature': 0.0,
        'seed': protocol['seed'],
        'cache_prompt': False,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'enable_thinking': False},
    }
    event('vision_smoke_start', engine=server.engine, profile=server.profile['id'])
    response = stream_request(server.base, '/v1/chat/completions', body, timeout=300)
    timings, usage, finish = response_metadata(response)
    answer = final_answer(response)
    low = answer.lower()
    has_red_3 = ('3' in low or 'three' in low) and 'red' in low
    has_blue_1 = ('1' in low or 'one' in low) and 'blue' in low
    row = {
        'profile': server.profile['id'],
        'engine': server.engine,
        'image_sha256': hashlib.sha256(png).hexdigest(),
        'answer': answer,
        'passed_check': bool(has_red_3 and has_blue_1),
        'first_token_seconds': response['first_token_seconds'],
        'elapsed_seconds': response['elapsed_seconds'],
        'timings': timings,
        'usage': usage,
        'finish_reason': finish,
    }
    write_json(directory / 'vision-smoke.json', row)
    event('vision_smoke_complete', engine=server.engine, profile=server.profile['id'],
          passed=row['passed_check'], ttft=row['first_token_seconds'], answer=answer[:160])
    return row


def padding_tokens(server, length, workload):
    # Scale line count dynamically so 64K, 131K, and 262K prompts always have enough tokens.
    approx_lines = max(4000, int(length // 12) + 2000)
    lines = []
    for i in range(approx_lines):
        digest = hashlib.sha256(f'kinfer-v2-rec-{i}'.encode()).hexdigest()[:16]
        if workload == 'code':
            lines.append(
                f'def record_{i}(value):\n    """Reference tag {digest}."""\n'
                f'    return (value * {i % 97 + 1}) + {i % 31}\n'
            )
        else:
            lines.append(
                f'Record {i}: Project {digest} stores verified engineering measurements '
                'about sparse inference, memory placement, and reproducible testing.\n'
            )
    tokens = server.tokenize(''.join(lines))
    if len(tokens) < length:
        raise RuntimeError(f'Not enough padding tokens: got {len(tokens)}, need {length}')
    return tokens[:length]


def speed_case(server, protocol, prompt_length, workload, repeat, output_length=None, greedy=False):
    suffix = (
        '\nWrite a complete Python implementation of a bounded LRU cache with tests.\n'
        if workload == 'code' else
        '\nWrite a detailed technical explanation of database transaction isolation '
        'with concrete anomaly examples and tradeoffs.\n'
    )
    suffix_tokens = server.tokenize(suffix)
    prefix = server.tokenize('Reference material follows.\n')
    fill = padding_tokens(server, prompt_length - len(prefix) - len(suffix_tokens), workload)
    prompt = prefix + fill + suffix_tokens
    assert len(prompt) == prompt_length
    out_n = output_length or protocol['speed']['output_tokens']
    if prompt_length + out_n > server.context_tokens:
        raise ValueError(f'Prompt {prompt_length} + output {out_n} exceeds {server.context_tokens}')
    gen = protocol['generation']
    body = {
        'prompt': prompt,
        'n_predict': out_n,
        'ignore_eos': True,
        'cache_prompt': False,
        'seed': protocol['seed'] + repeat,
        'return_tokens': True,
        'temperature': 0.0 if greedy else gen['temperature'],
        'top_p': 1.0 if greedy else gen['top_p'],
        'top_k': 1 if greedy else gen['top_k'],
        'min_p': 0.0 if greedy else gen['min_p'],
        'presence_penalty': 0.0 if greedy else gen['presence_penalty'],
        'repeat_penalty': 1.0 if greedy else gen['repeat_penalty'],
    }
    response = stream_request(
        server.base, '/completion', body,
        on_first_token=getattr(server.trace, 'first_token', None),
    )
    timings, usage, finish = response_metadata(response)
    predicted = timings.get('predicted_n')
    cached = timings.get('cache_n', 0)
    processed = timings.get('prompt_n', 0)
    valid = (predicted == out_n and processed + cached == prompt_length and cached <= 1)
    return {
        'engine': server.engine,
        'profile': server.profile['id'],
        'context_tokens': server.context_tokens,
        'prompt_tokens_requested': prompt_length,
        'output_tokens_requested': out_n,
        'workload': workload,
        'repeat': repeat,
        'valid': valid,
        'timings': timings,
        'usage': usage,
        'request_sha256': hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(',', ':')).encode()
        ).hexdigest(),
        'seed': body['seed'],
        'elapsed_seconds': response['elapsed_seconds'],
        'first_token_seconds': response['first_token_seconds'],
        'started_epoch_ns': response['started_epoch_ns'],
        'first_token_epoch_ns': response['first_token_epoch_ns'],
        'output': response['content'],
        'output_tokens': response['output_tokens'],
        'invalid_reason': None if valid else f'predicted={predicted}, processed={processed}, cached={cached}',
    }


def speed_suite(server, protocol, directory, prompt_lengths=None, output_length=None, greedy=False):
    event('warmup_start', engine=server.engine, profile=server.profile['id'])
    stream_request(server.base, '/completion', {
        'prompt': 'Warm up. Count from one to ten.',
        'n_predict': 32, 'cache_prompt': False, 'temperature': 0.0,
    }, timeout=180)
    event('warmup_complete', engine=server.engine, profile=server.profile['id'])
    write_json(directory / 'server-props.json', server.props)
    lengths = prompt_lengths or protocol['speed']['prompt_tokens']
    rows = []
    for length in lengths:
        repeats = protocol['speed']['short_repeats'] if length <= 8192 else protocol['speed']['long_repeats']
        workloads = ['code', 'prose'] if length in (512, 64512) else ['code']
        for workload in workloads:
            for repeat in range(repeats):
                label = f'{length}-{workload}-{repeat}'
                event('request_start', engine=server.engine, profile=server.profile['id'], label=label)
                with server.trace.collect(label):
                    row = speed_case(server, protocol, length, workload, repeat,
                                     output_length=output_length, greedy=greedy)
                row['instrumented'] = bool(server.profile.get('trace'))
                append_json(directory / 'speed.jsonl', row)
                rows.append(row)
                event('speed', engine=server.engine, profile=server.profile['id'],
                      prompt_tokens=length, workload=workload, valid=row['valid'],
                      tps=row['timings'].get('predicted_per_second'),
                      prompt_tps=row['timings'].get('prompt_per_second'),
                      ttft=row['first_token_seconds'],
                      draft_n=row['timings'].get('draft_n'),
                      draft_accepted=row['timings'].get('draft_n_accepted'))
                if not row['valid']:
                    raise RuntimeError(f"Request {label} failed validation: {row['invalid_reason']}")
    near_full = [r for r in rows if r['valid'] and r['prompt_tokens_requested'] == max(lengths)]
    return {
        'rows': len(rows),
        'near_full_prompt_tokens': max(lengths),
        'near_full_median_tps': statistics.median(
            r['timings']['predicted_per_second'] for r in near_full
            if r['timings'].get('predicted_per_second') is not None
        ) if near_full else None,
        'near_full_code_tps': next(
            (r['timings'].get('predicted_per_second') for r in near_full if r['workload'] == 'code'), None
        ),
        'near_full_prose_tps': next(
            (r['timings'].get('predicted_per_second') for r in near_full if r['workload'] == 'prose'), None
        ),
        'near_full_ttft_s': statistics.median(
            r['first_token_seconds'] for r in near_full
            if r.get('first_token_seconds') is not None
        ) if any(r.get('first_token_seconds') is not None for r in near_full) else None,
    }


def retrieval_suite(server, protocol, directory, filler_tokens=63000):
    rows = []
    filler = padding_tokens(server, filler_tokens, 'prose')
    for fraction in (0.1, 0.5, 0.9):
        secret = hashlib.sha256(f"{protocol['seed']}:qwen4:{fraction}".encode()).hexdigest()[:16]
        needle = server.tokenize(f'\nThe unique access code for the Aster-472 record is {secret}.\n')
        pos = int(len(filler) * fraction)
        content = server.detokenize(filler[:pos] + needle + filler[pos:])
        response = stream_request(server.base, '/v1/chat/completions', {
            'model': DEFAULT_SERVED_MODEL_NAME,
            'messages': [{'role': 'user', 'content': content + '\nReturn only the access code for Aster-472.'}],
            'max_tokens': 64,
            'temperature': 0.0,
            'cache_prompt': False,
            'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'enable_thinking': False},
        })
        timings, usage, _ = response_metadata(response)
        answer = final_answer(response)
        prompt_n = usage.get('prompt_tokens', timings.get('prompt_n', 0) + timings.get('cache_n', 0))
        row = {
            'depth': fraction, 'expected': secret, 'answer': answer,
            'correct': answer.strip() == secret, 'prompt_tokens': prompt_n,
            'timings': timings,
        }
        append_json(directory / 'retrieval.jsonl', row)
        event('retrieval', engine=server.engine, depth=fraction,
              correct=row['correct'], prompt_tokens=prompt_n)
        rows.append(row)
    return rows


def copy_lookup_bench(server, protocol, directory):
    """Measure verbatim copy throughput over a 2K-token prompt to test --lookup-ngram."""
    passage_tokens = padding_tokens(server, 1800, 'prose')
    passage = server.detokenize(passage_tokens)
    body = {
        'model': DEFAULT_SERVED_MODEL_NAME,
        'messages': [{
            'role': 'user',
            'content': passage + '\n\nRepeat the text above word for word starting from Record 0.',
        }],
        'max_tokens': 384,
        'temperature': 0.0,
        'seed': protocol['seed'],
        'cache_prompt': False,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'},
    }
    if server.engine == 'ninfer':
        body['reasoning_effort'] = 'off'
    event('copy_lookup_start', engine=server.engine, profile=server.profile['id'])
    response = stream_request(server.base, '/v1/chat/completions', body, timeout=600)
    timings, usage, finish = response_metadata(response)
    row = {
        'profile': server.profile['id'],
        'engine': server.engine,
        'tps': timings.get('predicted_per_second'),
        'prompt_tps': timings.get('prompt_per_second'),
        'first_token_seconds': response['first_token_seconds'],
        'elapsed_seconds': response['elapsed_seconds'],
        'timings': timings,
        'usage': usage,
        'finish_reason': finish,
        'answer_preview': final_answer(response)[:240],
    }
    write_json(directory / 'copy-lookup.json', row)
    event('copy_lookup_complete', engine=server.engine, profile=server.profile['id'],
          tps=row['tps'], draft_n=timings.get('draft_n'),
          draft_accepted=timings.get('draft_n_accepted'))
    return row


def thinking_math_bench(server, protocol, directory):
    """Measure speculative decode throughput on a reasoning-enabled math prompt (MTP2 vs DFlash2)."""
    prompt = (
        'How many ordered pairs of positive integers (a, b) satisfy a + b = 1000 '
        'such that neither a nor b contains the digit 0 in its base-10 representation? '
        'Show your reasoning carefully and end with "ANSWER: <number>".'
    )
    body = {
        'model': DEFAULT_SERVED_MODEL_NAME,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': 1024,
        'temperature': 0.0,
        'seed': protocol['seed'],
        'cache_prompt': False,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'high'},
    }
    if server.engine == 'ninfer':
        body['reasoning_effort'] = 'high'
    event('thinking_math_start', engine=server.engine, profile=server.profile['id'])
    response = stream_request(server.base, '/v1/chat/completions', body, timeout=600)
    timings, usage, finish = response_metadata(response)
    answer = final_answer(response)
    row = {
        'profile': server.profile['id'],
        'engine': server.engine,
        'tps': timings.get('predicted_per_second'),
        'first_token_seconds': response['first_token_seconds'],
        'elapsed_seconds': response['elapsed_seconds'],
        'timings': timings,
        'usage': usage,
        'finish_reason': finish,
        'answer': answer,
        'correct_738': '738' in answer,
    }
    write_json(directory / 'thinking-math.json', row)
    event('thinking_math_complete', engine=server.engine, profile=server.profile['id'],
          tps=row['tps'], correct=row['correct_738'],
          draft_n=timings.get('draft_n'), draft_accepted=timings.get('draft_n_accepted'))
    return row


def quality_request(server, task, protocol):
    thinking = task['dataset'] != 'ifeval'
    gen = protocol['generation']
    effort = gen['reasoning_effort'] if thinking else 'off'
    body = {
        'model': DEFAULT_SERVED_MODEL_NAME,
        'messages': [{'role': 'user', 'content': task['prompt']}],
        'max_tokens': gen['max_tokens'],
        'temperature': gen['temperature'],
        'top_p': gen['top_p'],
        'top_k': gen['top_k'],
        'min_p': gen['min_p'],
        'presence_penalty': gen['presence_penalty'],
        'repeat_penalty': gen['repeat_penalty'],
        'seed': protocol['seed'],
        'cache_prompt': False,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {
            'enable_thinking': thinking,
            'reasoning_effort': effort,
            'preserve_thinking': gen.get('preserve_thinking', True),
        },
    }
    if server.engine == 'ninfer':
        body['reasoning_effort'] = effort
    if not thinking:
        body.update(temperature=0.7, top_p=0.8, presence_penalty=1.5, max_tokens=2048)
    if 'max_tokens' in task:
        body['max_tokens'] = int(task['max_tokens'])
    response = stream_request(server.base, '/v1/chat/completions', body)
    timings, usage, finish = response_metadata(response)
    if not usage or finish is None:
        raise RuntimeError('Chat stream ended without final usage or finish_reason')
    return {
        'dataset': task['dataset'], 'task_id': task['task_id'],
        'answer': final_answer(response), 'response': response,
        'timings': timings, 'usage': usage, 'finish_reason': finish,
        'truncated': finish in ('length', 'limit') or usage.get('completion_tokens', 0) >= body['max_tokens'],
        'thinking': thinking,
    }


VALIDATED_SHORT_TASKS = [
    {
        'id': 'code_impl',
        'tier': 'short',
        'thinking': False,
        'max_tokens': 512,
        'prompt': (
            'Write a complete, self-contained Python implementation of a thread-safe bounded LRU cache '
            'with per-entry TTL expiration using only the standard library, plus 5 concise unit tests '
            'covering eviction, expiration, and concurrent updates. Output only clean Python code.'
        ),
    },
    {
        'id': 'code_review',
        'tier': 'short',
        'thinking': False,
        'max_tokens': 512,
        'prompt': (
            'Review the async Python token-bucket rate limiter below. List the concrete concurrency, '
            'clock-source, and resource bugs, then provide a corrected implementation.\n\n'
            '```python\n'
            'import asyncio, time\n\n'
            'class RateLimiter:\n'
            '    def __init__(self, rate: float, capacity: int):\n'
            '        self.rate = rate\n'
            '        self.capacity = capacity\n'
            '        self.tokens = capacity\n'
            '        self.updated = time.time()\n'
            '        self.waiters = []\n\n'
            '    async def acquire(self, cost: int = 1):\n'
            '        while True:\n'
            '            now = time.time()\n'
            '            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)\n'
            '            self.updated = now\n'
            '            if self.tokens >= cost:\n'
            '                self.tokens -= cost\n'
            '                return\n'
            '            fut = asyncio.get_event_loop().create_future()\n'
            '            self.waiters.append(fut)\n'
            '            await asyncio.sleep((cost - self.tokens) / self.rate)\n'
            '```'
        ),
    },
    {
        'id': 'prose_tech',
        'tier': 'short',
        'thinking': False,
        'max_tokens': 512,
        'prompt': (
            'Explain how speculative decoding with a parallel block drafter accelerates memory-bandwidth-bound '
            'LLM inference on dual GPUs. Cover draft verification, acceptance thresholds (draft_min_p), '
            'KV cache quantization tradeoffs, and tensor-parallel communication overhead in clear technical prose.'
        ),
    },
    {
        'id': 'json_struct',
        'tier': 'short',
        'thinking': False,
        'max_tokens': 512,
        'prompt': (
            'Convert the incident notes below into a single valid JSON object with keys '
            '"incident_id", "severity", "root_causes", "timeline", "impact", and "action_items" '
            '(each action item having "owner", "priority", and "task"). Output only valid JSON.\n\n'
            'Notes: INC-2026-418 (SEV2) on 2026-11-04. At 14:02 UTC deploy v4.12 rolled out a connection-pool '
            'change increasing max_idle_conns from 16 to 128 per pod across 40 API pods. At 14:09 UTC '
            'primary Postgres hit max_connections=4000, causing 503 errors for 18.4% of checkout requests '
            'affecting 12,400 users. At 14:15 UTC on-call paged; PgBouncer transaction pooling had been '
            'bypassed by a new read-replica fallback flag. At 14:24 UTC deploy rolled back and traffic '
            'recovered by 14:28 UTC. Follow-ups: enforce PgBouncer DSN validation in CI (Platform, P0), '
            'add connection-saturation alert at 75% (SRE, P1), cap per-pod pool size to 20 (Backend, P1).'
        ),
    },
    {
        'id': 'reasoning_math',
        'tier': 'short',
        'thinking': True,
        'max_tokens': 1024,
        'prompt': (
            'How many ordered pairs of positive integers (a, b) satisfy a + b = 1000 '
            'such that neither a nor b contains the digit 0 in its base-10 representation? '
            'Show your reasoning carefully and end with "ANSWER: <number>".'
        ),
    },
]


def _summarize_validated_rows(rows):
    valid = [r for r in rows if r.get('valid')]
    short_valid = [r for r in valid if r.get('tier') == 'short']
    long_valid = [r for r in valid if r.get('tier') == 'long']
    tot_tok = sum((r.get('predicted_n') or 0) for r in valid)
    tot_ms = sum((r.get('predicted_ms') or 0.0) for r in valid)
    tot_draft_n = sum((r.get('draft_n') or 0) for r in valid)
    tot_draft_acc = sum((r.get('draft_n_accepted') or 0) for r in valid)
    pooled_tps = (tot_tok / (tot_ms / 1000.0)) if tot_tok > 0 and tot_ms > 0 else None
    pooled_mat = mean_accepted_tokens(tot_tok, tot_draft_acc, tot_draft_n) if tot_tok > 0 else None
    accept_rate = (tot_draft_acc / tot_draft_n) if tot_draft_n > 0 else None

    long_ttfts = [r['ttft_s'] for r in long_valid if r.get('ttft_s') is not None]
    long_ptps = [r['prompt_tps'] for r in long_valid if r.get('prompt_tps') is not None]
    long_code = [r['tps'] for r in long_valid if r.get('task_id') == 'long_code_review' and r.get('tps')]
    long_doc = [r['tps'] for r in long_valid if r.get('task_id') == 'long_doc_synthesis' and r.get('tps')]

    def _r(val, digits=2):
        return round(float(val), digits) if val is not None else None

    return {
        'total_count': len(rows),
        'valid_count': len(valid),
        'loop_count': sum(1 for r in rows if r.get('loop')),
        'harmonic_tps': _r(harmonic_mean_tps(r.get('tps') for r in valid)),
        'pooled_tps': _r(pooled_tps),
        'short_harmonic_tps': _r(harmonic_mean_tps(r.get('tps') for r in short_valid)),
        'long_harmonic_tps': _r(harmonic_mean_tps(r.get('tps') for r in long_valid)),
        'long_code_tps': _r(harmonic_mean_tps(long_code)),
        'long_doc_tps': _r(harmonic_mean_tps(long_doc)),
        'long_ttft_s': _r(statistics.median(long_ttfts)) if long_ttfts else None,
        'long_prompt_tps': _r(harmonic_mean_tps(long_ptps)),
        'mat': _r(pooled_mat, 3),
        'draft_accept_rate': _r(accept_rate, 4),
        'per_task_tps': {r['task_id']: _r(r.get('tps')) for r in valid},
    }


def validated_speed_suite(server, protocol, directory, long_context_tokens=64000, regimes=('sampled', 'greedy')):
    """Chat-templated, non-repeating, loop-checked throughput benchmark (short + long, sampled + greedy)."""
    event('validated_warmup_start', engine=server.engine, profile=server.profile['id'])
    stream_request(server.base, '/v1/chat/completions', {
        'model': DEFAULT_SERVED_MODEL_NAME,
        'messages': [{'role': 'user', 'content': 'Count from one to ten.'}],
        'max_tokens': 32,
        'temperature': 0.0,
        'cache_prompt': False,
        'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'},
        **({'reasoning_effort': 'off'} if server.engine == 'ninfer' else {}),
    }, timeout=180)
    event('validated_warmup_complete', engine=server.engine, profile=server.profile['id'])
    write_json(directory / 'server-props.json', server.props)

    tasks = list(VALIDATED_SHORT_TASKS)
    if long_context_tokens and long_context_tokens + 1024 <= server.context_tokens:
        target_fill = int(long_context_tokens) - 1024
        code_ctx, code_toks = non_repeating_corpus_text(server, target_fill, domain='code', ngram=32)
        if has_repeated_ngram(code_toks, 32):
            raise RuntimeError('long_code_review prompt failed 32-token uniqueness check')
        doc_ctx, doc_toks = non_repeating_corpus_text(server, target_fill, domain='prose', ngram=32)
        if has_repeated_ngram(doc_toks, 32):
            raise RuntimeError('long_doc_synthesis prompt failed 32-token uniqueness check')
        tasks.extend([
            {
                'id': 'long_code_review',
                'tier': 'long',
                'thinking': False,
                'max_tokens': 512,
                'prompt': (
                    f'{code_ctx}\n\n'
                    'Analyze the Python standard library modules shown above. Identify three distinct '
                    'error-handling or resource-cleanup patterns used across different modules, cite '
                    'the exact class or function names, and write a compact Python helper applying '
                    'those patterns to a transactional file writer.'
                ),
            },
            {
                'id': 'long_doc_synthesis',
                'tier': 'long',
                'thinking': False,
                'max_tokens': 512,
                'prompt': (
                    f'{doc_ctx}\n\n'
                    'Synthesize a concise engineering guide comparing the API design conventions, '
                    'exception hierarchies, and concurrency or I/O caveats described across the '
                    'documentation excerpts above. Cite specific modules and functions.'
                ),
            },
        ])

    gen = protocol['generation']
    all_rows = []
    by_regime = {}
    for regime in regimes:
        regime_rows = []
        for task in tasks:
            thinking = bool(task['thinking'])
            effort = gen['reasoning_effort'] if thinking else 'off'
            body = {
                'model': DEFAULT_SERVED_MODEL_NAME,
                'messages': [{'role': 'user', 'content': task['prompt']}],
                'max_tokens': int(task['max_tokens']),
                'seed': protocol['seed'],
                'cache_prompt': False,
                'stream_options': {'include_usage': True},
                'chat_template_kwargs': {
                    'enable_thinking': thinking,
                    'reasoning_effort': effort,
                    'preserve_thinking': gen.get('preserve_thinking', True),
                },
            }
            if server.engine == 'ninfer':
                body['reasoning_effort'] = effort
            if regime == 'greedy':
                body.update(temperature=0.0, top_p=1.0, top_k=1, min_p=0.0,
                            presence_penalty=0.0, repeat_penalty=1.0)
            elif thinking:
                body.update(
                    temperature=gen['temperature'], top_p=gen['top_p'], top_k=gen['top_k'],
                    min_p=gen['min_p'], presence_penalty=gen['presence_penalty'],
                    repeat_penalty=gen['repeat_penalty'],
                )
            else:
                body.update(temperature=0.7, top_p=0.8, top_k=gen['top_k'], min_p=0.0,
                            presence_penalty=1.5, repeat_penalty=1.0)

            label = f"{regime}-{task['id']}"
            event('validated_request_start', engine=server.engine, profile=server.profile['id'], label=label)
            with server.trace.collect(label):
                response = stream_request(
                    server.base, '/v1/chat/completions', body, timeout=1800,
                    on_first_token=getattr(server.trace, 'first_token', None),
                )
            timings, usage, finish = response_metadata(response)
            full_text = '\n'.join(p for p in (response.get('reasoning_content'), response.get('content')) if p)
            loop_info = detect_repetition_loop(full_text)
            predicted_n = timings.get('predicted_n') or usage.get('completion_tokens') or 0
            predicted_ms = timings.get('predicted_ms')
            tps = timings.get('predicted_per_second')
            if tps is None and predicted_n > 0 and predicted_ms:
                tps = predicted_n / (predicted_ms / 1000.0)
            prompt_n = usage.get('prompt_tokens') or (timings.get('prompt_n', 0) + timings.get('cache_n', 0))
            draft_n = timings.get('draft_n')
            draft_acc = timings.get('draft_n_accepted')
            mat = mean_accepted_tokens(predicted_n, draft_acc, draft_n)
            valid = bool(predicted_n > 0 and finish is not None and not loop_info['loop'])
            row = {
                'engine': server.engine,
                'profile': server.profile['id'],
                'regime': regime,
                'task_id': task['id'],
                'tier': task['tier'],
                'thinking': thinking,
                'prompt_tokens': prompt_n,
                'predicted_n': predicted_n,
                'predicted_ms': predicted_ms,
                'tps': tps,
                'prompt_tps': timings.get('prompt_per_second'),
                'ttft_s': response['first_token_seconds'],
                'elapsed_s': response['elapsed_seconds'],
                'draft_n': draft_n,
                'draft_n_accepted': draft_acc,
                'mat': round(mat, 3) if mat is not None else None,
                'draft_accept_rate': round(draft_acc / draft_n, 4) if draft_n else None,
                'finish_reason': finish,
                'loop': loop_info['loop'],
                'loop_reason': loop_info['reason'],
                'valid': valid,
                'timings': timings,
                'usage': usage,
                'output_preview': full_text[:400],
                'output_tail': full_text[-300:] if len(full_text) > 400 else '',
            }
            append_json(directory / 'validated-speed.jsonl', row)
            regime_rows.append(row)
            all_rows.append(row)
            event('validated_speed', engine=server.engine, profile=server.profile['id'],
                  regime=regime, task=task['id'], prompt_tokens=prompt_n, predicted_n=predicted_n,
                  tps=tps, mat=row['mat'], loop=row['loop'], valid=valid)
        by_regime[regime] = _summarize_validated_rows(regime_rows)

    summary = {
        'long_context_tokens': long_context_tokens,
        'regimes': by_regime,
        'overall': _summarize_validated_rows(all_rows),
    }
    # Convenience top-level fields (prefer sampled production regime when present).
    primary = by_regime.get('sampled') or by_regime.get('greedy') or summary['overall']
    summary['near_full_prompt_tokens'] = long_context_tokens
    summary['near_full_median_tps'] = primary.get('long_harmonic_tps')
    summary['near_full_code_tps'] = primary.get('long_code_tps')
    summary['near_full_prose_tps'] = primary.get('long_doc_tps')
    summary['near_full_ttft_s'] = primary.get('long_ttft_s')
    write_json(directory / 'validated-speed-summary.json', summary)
    return summary
