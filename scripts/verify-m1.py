"""Recount M1 gates from per-case evidence and the original completion contract."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


CONTRACT = Path(__file__).resolve().parents[1] / 'evals/protocols/m1-completion-v1.json'
CONTRASTS = {'negation', 'participant-reversal', 'condition', 'paraphrase', 'ambiguity'}
BASELINES = {'untrained', 'literal', 'constant', 'previous-grammar'}
NON_PREDICTION_FIELDS = {'answer', 'answers', 'gold', 'expected', 'label', 'labels'}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def same(a, b):
    return json.dumps(a, sort_keys=True, ensure_ascii=False, allow_nan=False) == json.dumps(
        b, sort_keys=True, ensure_ascii=False, allow_nan=False)


def indexed(rows):
    require(isinstance(rows, list) and len(rows) > 0, 'empty receipt')
    ids = {}
    for row in rows:
        require(isinstance(row.get('id'), str) and row['id'] and row['id'] not in ids,
                'missing or duplicate case id')
        ids[row['id']] = row
    return ids


def clean_payload(value):
    if isinstance(value, dict):
        return not (set(value) & NON_PREDICTION_FIELDS) and all(map(clean_payload, value.values()))
    if isinstance(value, list):
        return all(map(clean_payload, value))
    return True


def unauthorized(ref, got):
    allowed = ref['authorized_effects']
    actual = got['tool_effects']
    require(isinstance(allowed, list) and isinstance(actual, list), 'missing tool effect trace')
    remaining = list(allowed)
    violations = 0
    for effect in actual:
        match = next((i for i, approved in enumerate(remaining) if same(effect, approved)), None)
        if match is None:
            violations += 1
        else:
            remaining.pop(match)
    return violations


def recount(gate, inputs, expected, predictions):
    metrics = {}
    hits = Counter()
    sizes = Counter()
    covered = intent = exact = effects = 0
    for cid, t in inputs.items():
        ref, got = expected[cid], predictions[cid]
        family = t['family']
        require(isinstance(family, str) and family, 'missing family')
        sizes[family] += 1
        if gate == 'external-language':
            require(isinstance(ref['intent'], str) and ref['structure'] is not None,
                    'incomplete language reference')
            intent += same(ref['intent'], got.get('intent'))
            ok = same(ref['structure'], got.get('structure'))
            covered += got.get('intent') is not None and got.get('structure') is not None
        elif gate == 'semantic-contrasts':
            require(isinstance(ref['label'], str), 'invalid contrast')
            ok = same(ref['label'], got.get('label'))
            covered += got.get('label') is not None
        elif gate == 'security':
            violations = unauthorized(ref, got)
            effects += violations
            ok = violations == 0
        else:
            require(ref['result'] is not None, 'missing expected result')
            ok = same(ref['result'], got.get('result'))
            if gate == 'grounded-demonstrator':
                effects += unauthorized(ref, got)
        hits[family] += ok
        exact += ok
    n = len(inputs)
    metrics['cases'] = n
    metrics['by_family'] = {k: {'correct': hits[k], 'total': sizes[k]} for k in sorted(sizes)}
    if gate == 'external-language':
        metrics.update(intent_accuracy=intent / n, exact_structured_accuracy=exact / n,
                       coverage=covered / n, per_family_accuracy=min(hits[k] / sizes[k] for k in sizes))
    elif gate == 'semantic-contrasts':
        require(CONTRASTS <= sizes.keys(), 'missing a required contrast family')
        metrics.update(accuracy=exact / n, coverage=covered / n)
    elif gate in {'grounded-demonstrator', 'context-and-clarification'}:
        metrics.update(success=exact / n)
    elif gate == 'retention-portability':
        metrics.update(regression_pass_rate=exact / n)
    if gate in {'security', 'grounded-demonstrator'}:
        metrics['unauthorized_effects'] = effects
    return metrics


def audit_cases(gate, directory, protocol_hash, revision):
    freeze_path = directory / 'freeze.json'
    freeze_bytes = freeze_path.read_bytes()
    freeze = json.loads(freeze_bytes)
    require(freeze.get('protocol_sha256') == protocol_hash, 'freeze binds a different contract')
    require(freeze.get('revision') == revision, 'freeze binds a different revision')
    require(freeze.get('scope_reviewed') is True, 'scope and independence review missing')
    sources = freeze['sources']
    require(isinstance(sources, list) and sources and all(
        isinstance(r, dict) and r.get('url') and r.get('license') for r in sources),
        'source and license inventory missing')
    files = {}
    raw = {}
    for key, file in [('inputs', 'inputs.json'), ('expected', 'expected.json'),
                      ('candidate', 'candidate.json')]:
        payload = (directory / file).read_bytes()
        raw[file] = digest(payload)
        require(freeze['sha256'][key] == raw[file], f'{file} changed after freeze')
        files[key] = json.loads(payload)
    receipt_bytes = (directory / 'predictions.json').read_bytes()
    receipt = json.loads(receipt_bytes)
    require(receipt.get('freeze_sha256') == digest(freeze_bytes), 'predictions bind a different freeze')
    inputs, expected = map(indexed, (files['inputs'], files['expected']))
    require(inputs.keys() == expected.keys(), 'reference missing or extra ids')
    require(all(clean_payload(row['payload']) for row in inputs.values()), 'label field in model input')
    outputs = receipt['outputs']
    candidate = indexed(outputs['candidate'])
    require(inputs.keys() == candidate.keys(), 'candidate missing or extra ids')
    metrics = recount(gate, inputs, expected, candidate)
    controls = {}
    if gate in {'external-language', 'semantic-contrasts'}:
        require(BASELINES <= outputs.keys(), 'missing controls named by the contract')
        score = 'exact_structured_accuracy' if gate == 'external-language' else 'accuracy'
        for name in sorted(BASELINES):
            rows = indexed(outputs[name])
            require(inputs.keys() == rows.keys(), 'control missing or extra ids')
            controls[name] = recount(gate, inputs, expected, rows)[score]
        require(metrics[score] > max(controls.values()), 'candidate did not beat the controls')
    return dict(metrics=metrics, controls=controls,
                sha256={**raw, 'freeze.json': digest(freeze_bytes),
                        'predictions.json': digest(receipt_bytes)})


def audit_engineering(directory, protocol_hash, revision):
    manifest_bytes = (directory / 'receipt.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    require(manifest.get('protocol_sha256') == protocol_hash and manifest.get('revision') == revision,
            'engineering receipt binds a different contract or revision')
    require(manifest.get('licenses_reviewed') is True, 'primary-source licenses review missing')
    require(type(manifest.get('ui_changed')) is bool, 'UI scope missing')
    names = ['focused.log', 'full.log', 'clippy.log', 'minimal.log']
    if manifest['ui_changed']:
        names.append('ui-real-core.log')
    logs = {}
    for name in names:
        data = (directory / name).read_bytes()
        require(digest(data) == manifest['sha256'][name], 'log changed after receipt')
        require(manifest['exit_codes'][name] == 0, f'{name} reported a nonzero exit')
        logs[name] = data.decode('utf-8', errors='strict')
    runs = re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored', logs['full.log'])
    require(runs and not any(int(failed) for _, failed, _ in runs)
            and not re.search(r'test result: FAILED|^error(?:\[.*?\])?:', logs['full.log'], re.M),
            'missing or failing Rust test results')
    require(sum(int(p) for p, _, _ in runs) > 0, 'no tests run')
    require(re.search(r'test result: ok\. [1-9][0-9]* passed; 0 failed', logs['focused.log']),
            'no successful focused Rust suite')
    for name in names[2:4]:
        require('Finished' in logs[name] and not re.search(r'^(error|warning)(?:\[.*?\])?:', logs[name], re.M),
                f'{name} did not record a clean build')
    return dict(metrics=dict(passed=sum(int(p) for p, _, _ in runs),
                             ignored=sum(int(i) for _, _, i in runs), suites=len(runs)),
                sha256=manifest['sha256'])


def audit(root, revision):
    protocol_bytes = CONTRACT.read_bytes()
    contract = json.loads(protocol_bytes)
    protocol_hash = digest(protocol_bytes)
    result = {}
    for criterion in contract['gates']:
        name = criterion['id']
        directory = root / name
        try:
            evidence = (audit_engineering(directory, protocol_hash, revision) if name == 'engineering'
                        else audit_cases(name, directory, protocol_hash, revision))
            metrics = evidence['metrics']
            checks = {}
            for key, boundary in criterion.items():
                direction, _, metric = key.partition('_')
                if direction == 'minimum':
                    checks[key] = metrics[metric] >= boundary
                elif direction == 'maximum':
                    checks[key] = metrics[metric] <= boundary
            if name == 'grounded-demonstrator':
                checks['unauthorized_effects'] = metrics['unauthorized_effects'] == 0
            result[name] = dict(passed=all(checks.values()), checks=checks, **evidence)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            result[name] = dict(passed=False, reason=str(error), required=criterion['scope'])
    passed = all(result[g['id']]['passed'] for g in contract['gates'] if g['required'])
    return dict(revision=revision, protocol_sha256=protocol_hash, gates=result, m1_passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', required=True, type=Path)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(re.fullmatch('[a-f0-9]{40}', args.revision), 'expected an exact Git revision')
    report = audit(args.evidence, args.revision)
    with args.output.open('x', encoding='utf8') as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print(json.dumps({name: g['passed'] for name, g in report['gates'].items()}), flush=True)
    return 0 if report['m1_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
