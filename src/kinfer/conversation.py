"""Multi-turn prefix reuse and cached-vs-cold state verification across GDN, QSA, and PLE."""
from .common import DEFAULT_SERVED_MODEL_NAME, append_json, event, final_answer, write_json
from .measure import padding_tokens, response_metadata, stream_request


def conversation_request(server, protocol, prompt, cache, output_tokens=128):
    if len(prompt) + output_tokens > server.context_tokens:
        raise ValueError('Conversation request exceeds context capacity')
    event('conversation_request_start', engine=server.engine, profile=server.profile['id'],
          prompt_tokens=len(prompt), cache_prompt=cache)
    response = stream_request(server.base, '/completion', {
        'prompt': prompt,
        'n_predict': output_tokens,
        'ignore_eos': True,
        'cache_prompt': cache,
        'temperature': 0.0,
        'seed': protocol['seed'],
        'return_tokens': True,
        'repeat_penalty': 1.0,
        'presence_penalty': 0.0,
    })
    timings, _, _ = response_metadata(response)
    processed = timings.get('prompt_n', 0)
    cached = timings.get('cache_n', 0)
    tokens = response['output_tokens']
    if timings.get('predicted_n') != output_tokens or processed + cached != len(prompt):
        raise RuntimeError(f'Conversation accounting mismatch: predicted={timings.get("predicted_n")}, '
                           f'processed={processed}, cached={cached}, prompt={len(prompt)}')
    return {
        'prompt_tokens': len(prompt),
        'cache_prompt': cache,
        'cached_tokens': cached,
        'output_tokens': tokens,
        'output': response['content'],
        'timings': timings,
        'first_token_seconds': response['first_token_seconds'],
        'elapsed_seconds': response['elapsed_seconds'],
    }


def conversation_suite(server, protocol, output, base_tokens=16384):
    """Compare cached multi-turn append and edited-prefix states against fresh cold evaluation."""
    suffix = server.tokenize('\nExplain transaction isolation with a concrete example.\n')
    prompt = padding_tokens(server, base_tokens - len(suffix), 'prose') + suffix
    previous = conversation_request(server, protocol, prompt, cache=True)
    append_json(output / 'conversation-requests.jsonl', {'case': 'seed', **previous})
    cases = []
    for label in ('append-turn1', 'edit-prefix'):
        if label.startswith('append'):
            prompt = prompt + previous['output_tokens'] + server.tokenize(
                '\nUser: Explain one more practical consequence.\nAssistant:')
        else:
            prompt = list(prompt)
            pos = len(prompt) * 3 // 4
            replacement = next((t for t in server.tokenize(' revised verified record') if t != prompt[pos]), None)
            if replacement is None:
                raise RuntimeError('Could not synthesize an edited prefix token')
            prompt[pos] = replacement
        warm = conversation_request(server, protocol, prompt, cache=True)
        append_json(output / 'conversation-requests.jsonl', {'case': label, 'mode': 'cached', **warm})
        cold = conversation_request(server, protocol, prompt, cache=False)
        append_json(output / 'conversation-requests.jsonl', {'case': label, 'mode': 'cold', **cold})
        entry = {
            'case': label,
            'prompt_tokens': len(prompt),
            'identical_output_tokens': warm['output_tokens'] == cold['output_tokens'],
            'identical_output_text': warm['output'] == cold['output'],
            'cached_tokens': warm['cached_tokens'],
            'reuse_observed': warm['cached_tokens'] > 1,
            'cached_ttft_s': warm['first_token_seconds'],
            'cold_ttft_s': cold['first_token_seconds'],
        }
        cases.append(entry)
        event('conversation_pair', engine=server.engine, profile=server.profile['id'], **entry)
        previous = cold
    report = {
        'engine': server.engine,
        'profile': server.profile['id'],
        'status': 'matched' if all(c['identical_output_text'] for c in cases) else 'diverged',
        'cases': cases,
    }
    write_json(output / 'conversation-comparison.json', report)
    return report


def _chat_turn(server, protocol, messages, cache, max_tokens=128):
    event('chat_conversation_request_start', engine=server.engine, profile=server.profile['id'],
          turns=len(messages), cache_prompt=cache)
    body = {
        'model': DEFAULT_SERVED_MODEL_NAME,
        'messages': messages,
        'max_tokens': max_tokens,
        'temperature': 0.0,
        'seed': protocol['seed'],
        'cache_prompt': cache,
        'repeat_penalty': 1.0,
        'presence_penalty': 0.0,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'enable_thinking': False, 'reasoning_effort': 'off'},
    }
    if server.engine == 'ninfer':
        body['reasoning_effort'] = 'off'
    response = stream_request(server.base, '/v1/chat/completions', body)
    timings, usage, finish = response_metadata(response)
    return {
        'cache_prompt': cache,
        'cached_tokens': timings.get('cache_n', 0),
        'prompt_tokens': usage.get('prompt_tokens', timings.get('prompt_n', 0) + timings.get('cache_n', 0)),
        'output': final_answer(response),
        'timings': timings,
        'usage': usage,
        'finish_reason': finish,
        'first_token_seconds': response['first_token_seconds'],
        'elapsed_seconds': response['elapsed_seconds'],
    }


def chat_conversation_suite(server, protocol, output, base_tokens=16384):
    """Compare cached vs cold multi-turn /v1/chat/completions append and edited-prefix states."""
    filler = server.detokenize(padding_tokens(server, base_tokens - 128, 'prose'))
    user_turn1 = filler + '\n\nExplain database transaction isolation with one concrete example in two sentences.'
    seed_messages = [{'role': 'user', 'content': user_turn1}]
    seed_resp = _chat_turn(server, protocol, seed_messages, cache=True)
    append_json(output / 'chat-conversation-requests.jsonl', {'case': 'seed', **seed_resp})

    cases = []
    # Case 1: append turn 2 after assistant reply
    append_messages = [
        {'role': 'user', 'content': user_turn1},
        {'role': 'assistant', 'content': seed_resp['output']},
        {'role': 'user', 'content': 'Explain one more practical consequence in two sentences.'},
    ]
    # Case 2: edit a single token ~3/4 through the first user prompt
    cut = len(user_turn1) * 3 // 4
    edited_user1 = user_turn1[:cut] + ' [REVISED-VERIFIED-RECORD] ' + user_turn1[cut:]
    edit_messages = [
        {'role': 'user', 'content': edited_user1},
        {'role': 'assistant', 'content': seed_resp['output']},
        {'role': 'user', 'content': 'Explain one more practical consequence in two sentences.'},
    ]

    for label, msgs in (('append-turn1', append_messages), ('edit-prefix', edit_messages)):
        warm = _chat_turn(server, protocol, msgs, cache=True)
        append_json(output / 'chat-conversation-requests.jsonl', {'case': label, 'mode': 'cached', **warm})
        cold = _chat_turn(server, protocol, msgs, cache=False)
        append_json(output / 'chat-conversation-requests.jsonl', {'case': label, 'mode': 'cold', **cold})
        entry = {
            'case': label,
            'prompt_tokens': warm['prompt_tokens'],
            'identical_output_text': warm['output'] == cold['output'],
            'cached_tokens': warm['cached_tokens'],
            'reuse_observed': warm['cached_tokens'] > 1,
            'cached_ttft_s': warm['first_token_seconds'],
            'cold_ttft_s': cold['first_token_seconds'],
            'cached_preview': warm['output'][:160],
            'cold_preview': cold['output'][:160],
        }
        cases.append(entry)
        event('chat_conversation_pair', engine=server.engine, profile=server.profile['id'], **entry)

    report = {
        'engine': server.engine,
        'profile': server.profile['id'],
        'status': 'matched' if all(c['identical_output_text'] for c in cases) else 'diverged',
        'cases': cases,
    }
    write_json(output / 'chat-conversation-comparison.json', report)
    return report
