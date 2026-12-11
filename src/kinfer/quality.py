"""Official benchmark scoring for EvalPlus, MMLU-Pro, IFEval, and GSM8K."""
import decimal
import json
import os
import random
import re
import subprocess
import sys
import time

from .common import append_json, event, write_json
from .measure import quality_request


def multiple_choice(answer):
    matches = re.findall(r'(?im)^\s*ANSWER:\s*([A-J])\s*[.)]?\s*$', answer)
    return matches[-1].upper() if matches else None


def numeric_answer(answer):
    matches = re.findall(r'(?im)^\s*ANSWER:\s*([-+]?\$?[\d,]+(?:\.\d+)?)\s*[.]?\s*$', answer)
    if not matches:
        return None
    try:
        return decimal.Decimal(matches[-1].replace(',', '').replace('$', ''))
    except decimal.InvalidOperation:
        return None


def extract_code(answer):
    fenced = re.findall(r'```(?:python|py)?\s*\n(.*?)```', answer, flags=re.S | re.I)
    if fenced:
        return max(fenced, key=len).strip() + '\n'
    return answer.strip() + '\n'


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    p = successes / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / (1 + z * z / total)
    return [max(0.0, center - half), min(1.0, center + half)]


def run_suite(server, tasks, protocol, directory, deadline=None):
    responses = []
    for task in tasks:
        if deadline is not None and time.time() > deadline - 600:
            event('quality_deferred_time_limit', remaining=len(tasks) - len(responses))
            break
        try:
            row = quality_request(server, task, protocol)
            row['status'] = 'ok'
        except Exception as exc:
            row = {'dataset': task['dataset'], 'task_id': task['task_id'],
                   'status': 'request_error', 'error': str(exc), 'answer': ''}
        append_json(directory / 'responses.jsonl', row)
        responses.append(row)
        event('quality_response', dataset=row['dataset'], task_id=row['task_id'],
              status=row['status'], truncated=row.get('truncated'))
        if row['status'] != 'ok' and server.process.poll() is not None:
            raise RuntimeError('Server died during quality evaluation')
    return responses


def score(tasks, responses, protocol, scratch, directory):
    by_id = {(x['dataset'], x['task_id']): x for x in responses}
    scores = []
    for task in tasks:
        resp = by_id.get((task['dataset'], task['task_id']))
        result = {'dataset': task['dataset'], 'task_id': task['task_id'],
                  'correct': False, 'status': 'missing_response'}
        if resp:
            result['status'] = resp['status']
            result['truncated'] = resp.get('truncated', False)
            if resp['status'] == 'ok':
                ans = resp['answer']
                try:
                    if task['dataset'] == 'mmlu_pro':
                        result['prediction'] = multiple_choice(ans)
                        result['correct'] = result['prediction'] == task['answer']
                    elif task['dataset'] == 'gsm8k':
                        pred = numeric_answer(ans)
                        result['prediction'] = str(pred)
                        result['correct'] = pred == decimal.Decimal(task['answer'].replace(',', ''))
                    elif task['dataset'] == 'ifeval':
                        from instruction_following_eval import evaluation_lib
                        import langdetect
                        langdetect.DetectorFactory.seed = protocol['seed']
                        random.seed(protocol['seed'])
                        ex = evaluation_lib.InputExample(**task['ifeval_input'])
                        strict = evaluation_lib.test_instruction_following_strict(ex, {task['prompt']: ans})
                        loose = evaluation_lib.test_instruction_following_loose(ex, {task['prompt']: ans})
                        result.update(correct=strict.follow_all_instructions,
                                      loose_correct=loose.follow_all_instructions)
                    else:
                        result['status'] = 'pending_execution'
                except Exception as exc:
                    result.update(status='scorer_error', error=str(exc))
        scores.append(result)

    for dataset, var in (('humaneval', 'HUMANEVAL_OVERRIDE_PATH'), ('mbpp', 'MBPP_OVERRIDE_PATH')):
        selected = [x for x in tasks if x['dataset'] == dataset]
        if not selected:
            continue
        source = {x['task_id']: x for x in (json.loads(line) for line in
                  (scratch / f'{dataset}-raw.jsonl').read_text().splitlines() if line)}
        fixture = scratch / f'{dataset}-subset.jsonl'
        fixture.write_text(''.join(json.dumps(source[x['task_id']]) + '\n' for x in selected))
        samples = directory / f'{dataset}-samples.jsonl'
        samples.write_text(''.join(json.dumps({
            'task_id': x['task_id'],
            'solution': extract_code(by_id.get((dataset, x['task_id']), {}).get('answer', '')),
        }) + '\n' for x in selected))
        env = dict(os.environ, **{var: str(fixture), 'EVALPLUS_CACHE_DIR': str(scratch / 'evalplus-cache')})
        log = directory / f'{dataset}-evaluation.log'
        with log.open('w') as handle:
            proc = subprocess.run(
                [sys.executable, '-m', 'evalplus.evaluate', '--dataset', dataset,
                 '--samples', str(samples), '--parallel', '2',
                 '--min-time-limit', '1', '--gt-time-limit-factor', '4'],
                stdout=handle, stderr=subprocess.STDOUT, env=env, timeout=900,
            )
        result_path = samples.with_name(samples.stem + '_eval_results.json')
        if proc.returncode or not result_path.exists():
            for r in scores:
                if r['dataset'] == dataset:
                    r.update(status='scorer_error', error=log.read_text(errors='replace')[-4000:])
            continue
        evaluated = json.loads(result_path.read_text())['eval']
        for r in scores:
            if r['dataset'] == dataset:
                rec = evaluated.get(r['task_id'], [])
                if not rec:
                    r.update(status='scorer_error', error='EvalPlus omitted task')
                else:
                    r['correct'] = rec[0].get('base_status') == 'pass' and rec[0].get('plus_status') == 'pass'
                    if r['status'] == 'pending_execution':
                        r['status'] = 'ok'

    for row in scores:
        append_json(directory / 'scores.jsonl', row)
    summary = {}
    for dataset in sorted({x['dataset'] for x in tasks}):
        subset = [x for x in scores if x['dataset'] == dataset]
        passed = sum(x['correct'] for x in subset)
        errors = sum(x['status'] == 'scorer_error' for x in subset)
        summary[dataset] = {
            'planned': len(subset), 'passed': passed,
            'scorer_errors': errors,
            'request_errors': sum(x['status'] == 'request_error' for x in subset),
            'truncated': sum(x.get('truncated', False) for x in subset),
            'accuracy': passed / len(subset) if not errors else None,
            'wilson_95': wilson(passed, len(subset)) if not errors else None,
        }
    write_json(directory / 'quality-summary.json', summary)
    event('quality_summary', scores=summary)
    return summary
