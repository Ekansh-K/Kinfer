"""Pinned public benchmarks and deterministic screening subsets."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request

from .common import event, sha256_file, stable_sample, validate_http_url, write_json


IFEVAL_SHA256 = {
    'evaluation_lib.py': '35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c',
    'instructions.py': '60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf',
    'instructions_registry.py': 'ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc',
    'instructions_util.py': 'a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b',
    'data/input_data.jsonl': '67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49',
}


def _download(url, path, expected_sha256=None):
    validate_http_url(url, require_https=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and expected_sha256 and sha256_file(path) == expected_sha256:
        return path
    part = path.with_suffix(path.suffix + '.part')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp, part.open('wb') as handle:
                shutil.copyfileobj(resp, handle)
            if expected_sha256:
                digest = sha256_file(part)
                if digest != expected_sha256:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f'SHA-256 mismatch for {path.name}: got {digest}, expected {expected_sha256}')
            part.replace(path)
            break
        except OSError:
            part.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2)
    return path


def prepare(protocol, scratch, output):
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from evalplus.data.humaneval import _ready_human_eval_plus_path
    from evalplus.data.mbpp import _ready_mbpp_plus_path
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    counts, seed = protocol['screen_counts'], protocol['seed']
    scratch, output = Path(scratch), Path(output)
    scratch.mkdir(parents=True, exist_ok=True)
    items, hashes = [], {}

    for dataset, loader in (('humaneval', get_human_eval_plus), ('mbpp', get_mbpp_plus)):
        event('dataset_start', dataset=dataset)
        problems = loader()
        source = Path((_ready_human_eval_plus_path if dataset == 'humaneval' else _ready_mbpp_plus_path)())
        hashes[dataset] = sha256_file(source)
        (scratch / f'{dataset}-raw.jsonl').write_bytes(source.read_bytes())
        for task_id, problem in stable_sample(list(problems.items()), counts[dataset], lambda x: x[0], seed):
            prompt = ('Write a complete, self-contained Python solution to the following task. '
                      'Return the solution in a single Python code block.\n\n' + problem['prompt'])
            items.append({'dataset': dataset, 'task_id': task_id, 'prompt': prompt,
                          'entry_point': problem['entry_point']})

    spec = protocol['datasets']['mmlu_pro']
    event('dataset_start', dataset='mmlu_pro')
    path = hf_hub_download(spec['repo'], spec['file'], repo_type='dataset',
                           revision=spec['revision'], cache_dir=str(scratch / 'datasets'))
    hashes['mmlu_pro'] = sha256_file(path)
    rows = pq.read_table(path).to_pylist()
    for category in sorted({r['category'] for r in rows}):
        chosen = stable_sample([r for r in rows if r['category'] == category],
                               counts['mmlu_pro_per_category'], lambda r: r['question_id'], seed)
        for r in chosen:
            opts = '\n'.join(f'{chr(65 + i)}. {v}' for i, v in enumerate(r['options']))
            prompt = ('Solve the following multiple-choice question. You may reason first. '
                      'End your final answer with exactly "ANSWER: X".\n\n' + r['question'] + '\n' + opts)
            items.append({'dataset': 'mmlu_pro', 'task_id': str(r['question_id']),
                          'category': category, 'prompt': prompt, 'answer': r['answer']})

    spec = protocol['datasets']['ifeval']
    event('dataset_start', dataset='ifeval')
    directory = scratch / 'official/instruction_following_eval'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / '__init__.py').touch()
    for filename in ('evaluation_lib.py', 'instructions.py', 'instructions_registry.py',
                     'instructions_util.py', 'data/input_data.jsonl'):
        url = (f"https://raw.githubusercontent.com/{spec['repo']}/{spec['revision']}/"
               f'instruction_following_eval/{filename}')
        downloaded = _download(url, directory / filename, expected_sha256=IFEVAL_SHA256.get(filename))
        hashes['ifeval/' + filename] = sha256_file(downloaded)
    import nltk
    import os
    nltk_dir = scratch / 'nltk_data'
    nltk_dir.mkdir(parents=True, exist_ok=True)
    os.environ['NLTK_DATA'] = str(nltk_dir)
    for pkg in ('punkt', 'punkt_tab'):
        nltk.download(pkg, download_dir=str(nltk_dir), quiet=True)
    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))

    rows = [json.loads(x) for x in (directory / 'data/input_data.jsonl').read_text().splitlines() if x]
    for r in stable_sample(rows, counts['ifeval'], lambda r: r['key'], seed):
        items.append({'dataset': 'ifeval', 'task_id': str(r['key']), 'prompt': r['prompt'], 'ifeval_input': r})

    spec = protocol['datasets']['gsm8k']
    event('dataset_start', dataset='gsm8k')
    path = hf_hub_download(spec['repo'], spec['file'], repo_type='dataset',
                           revision=spec['revision'], cache_dir=str(scratch / 'datasets'))
    hashes['gsm8k'] = sha256_file(path)
    rows = pq.read_table(path).to_pylist()
    for r in stable_sample(rows, counts['gsm8k'], lambda r: r['question'], seed):
        items.append({
            'dataset': 'gsm8k',
            'task_id': hashlib.sha256(r['question'].encode()).hexdigest()[:16],
            'prompt': r['question'] + '\nReason carefully and end your final answer with "ANSWER: <number>".',
            'answer': r['answer'].rsplit('####', 1)[-1].strip(),
        })

    manifest = {
        'seed': seed, 'sources': protocol['datasets'], 'hashes': hashes,
        'task_set_sha256': hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest(),
    }
    write_json(output / 'dataset-manifest.json', manifest)
    write_json(output / 'screen-tasks.json', items)
    sys.path.insert(0, str(scratch / 'official'))
    return items
