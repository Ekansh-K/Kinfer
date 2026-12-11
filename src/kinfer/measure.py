"""Streaming throughput benchmarks, synthetic multimodal vision check, and 64K retrieval."""
import base64
import hashlib
import json
import statistics
import struct
import time
import urllib.request
import zlib

from .common import DEFAULT_SERVED_MODEL_NAME, absolute_deadline, append_json, event, final_answer, write_json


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
