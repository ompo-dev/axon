"""Run matched, offline native training controls against a frozen ScoNe reserve."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import runpy
import shutil
import statistics
import time


VARIANTS = ('initial', 'gold', 'permuted', 'teacher', 'verified')
EPOCHS = 8
SEED = 804161
TEACHER_WEIGHT = 0.35
REPLAY_SIZE = 384
BOOTSTRAPS = 4000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    def normalize(text):
        return ' '.join(re.findall(r'[^\W_]+', text.casefold()))
    return tuple(sorted(normalize(row[name]) for name in ('premise', 'hypothesis')))


def teacher_scores(path, ids):
    scores = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        name, probability = row['id'], row['prob_entailment']
        if name in scores or (probability is not None and not 0 <= probability <= 1):
            raise ValueError(f'Invalid probability record {name}')
        scores[name] = probability
    if set(scores) != set(ids):
        raise ValueError(f'Teacher coverage differs from frozen inputs in {path}')
    return scores


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        stream.write('\n')


def predict(process, rows, binary):
    results = []
    for row in rows:
        start = time.perf_counter_ns()
        proposal = process.q('predict', premise=row['premise'], hypothesis=row['hypothesis'])['proposal']
        elapsed = (time.perf_counter_ns() - start) / 1000
        p = proposal['probabilities'][0]
        label = int(p >= 0.5) if binary else proposal['label']
        results.append(dict(id=row['id'], group=row['group'], family=row.get('family'),
                            label=row['label'], correct=(label == row['label']),
                            p=p, prediction=label, us=elapsed))
    return results


def binary_metrics(rows):
    labeled = [r for r in rows if r['p'] is not None]
    if not labeled:
        return dict(n=len(rows), coverage=0, correct=0, accuracy=0)
    by_family = defaultdict(list)
    by_group = defaultdict(list)
    for row in rows:
        by_family[row['family']].append(row['correct'])
        by_group[row['group']].append(row['correct'])
    p = [max(1e-9, min(1-1e-9, r['p'])) for r in labeled]
    correct = sum(r['correct'] for r in rows)
    return dict(n=len(rows), coverage=len(labeled)/len(rows), correct=correct,
                accuracy=correct/len(rows), full_groups=sum(all(g) for g in by_group.values()),
                groups=len(by_group),
                brier=statistics.mean((r['p']-r['label'])**2 for r in labeled),
                nll=statistics.mean(-math.log(q if r['label'] else 1-q) for r, q in zip(labeled, p)),
                families={g: dict(correct=sum(v), n=len(v)) for g, v in sorted(by_family.items())})


def paired_groups(a, b):
    differences = defaultdict(int)
    for old, new in zip(a, b, strict=True):
        if old['id'] != new['id']:
            raise ValueError('Misaligned predictions')
        differences[old['group']] += int(new['correct']) - int(old['correct'])
    groups = list(differences.values())
    rng = random.Random(SEED)
    samples = sorted(sum(rng.choices(groups, k=len(groups))) / len(a) for _ in range(BOOTSTRAPS))
    return dict(delta=sum(groups)/len(a), ci95=[samples[BOOTSTRAPS//40], samples[39*BOOTSTRAPS//40-1]])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('protocol', type=Path)
    cli.add_argument('parent', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    source = args.protocol
    build = runpy.run_path(str(Path(__file__).with_name('audit-m1-entailment.py')))
    training_sick = build['load']()
    freeze = json.loads((source/'freeze.json').read_bytes())
    for file, sha in freeze['file_hashes'].items():
        if digest(source/file) != sha:
            raise ValueError(f'Frozen input changed {file}')
    train, dev, reserve = (json.loads((source/file).read_bytes())
                           for file in ('train.json', 'dev.json', 'reserve.json'))
    scores = teacher_scores(source/'teacher-train.jsonl', (r['id'] for r in train))
    frozen_reference = json.loads((source/'teacher-reference-inputs.json').read_bytes())
    calibration = teacher_scores(source/'teacher-reference.jsonl', (r['id'] for r in frozen_reference))
    # Also disallow exact normalized overlap with the previous supervised SICK training.
    sick_keys = {key(r) for r in training_sick['TRAIN']}
    seen = sick_keys | {key(r) for r in train+dev}
    overlapping = {r['group'] for r in reserve if key(r) in seen}
    reserve = [r for r in reserve if r['group'] not in overlapping]
    retention = training_sick['TEST']
    replay = random.Random(SEED).sample(training_sick['TRAIN'], REPLAY_SIZE)

    rng = random.Random(SEED)
    targets = {}
    teacher_gated = 0
    for row in train:
        name, y = row['id'], row['label']
        p = scores[name]
        agreed = p is not None and int(p >= 0.5) == y
        teacher_gated += agreed
        targets[name] = dict(gold=y, teacher=y if p is None else p,
                             verified=(1-TEACHER_WEIGHT)*y+TEACHER_WEIGHT*p if agreed else y)
    # Shuffling verified targets within the gold class preserves the entire
    # smoothing distribution, including the mass of examples with no smoothing.
    for label in (0, 1):
        ids = [r['id'] for r in train if r['label'] == label]
        values = [targets[name]['verified'] for name in ids]
        rng.shuffle(values)
        for name, value in zip(ids, values, strict=True):
            targets[name]['permuted'] = value

    args.output.mkdir()
    parent = args.parent.read_bytes()
    if len(parent) != 49161 or parent[:9] != b'AXEN0001\x04':
        raise ValueError('Invalid Scoped parent')
    orders = []
    for epoch in range(EPOCHS):
        order = [(True, i) for i in range(len(train))] + [(False, i) for i in range(len(replay))]
        random.Random(SEED+epoch).shuffle(order)
        orders.append(order)
    write(args.output/'manifest.json', dict(protocol=digest(source/'freeze.json'),
          teacher_train=digest(source/'teacher-train.jsonl'),
          teacher_reference=digest(source/'teacher-reference.jsonl'),
          student_executable=digest(build['EXE']), script=digest(Path(__file__)),
          parent=digest(args.parent), seed=SEED, epochs=EPOCHS, teacher_weight=TEACHER_WEIGHT,
          variants=VARIANTS, replay_ids=[r['id'] for r in replay],
          excluded_reserve_groups=sorted(overlapping), train=len(train), dev=len(dev),
          reserve=len(reserve), teacher_verified=teacher_gated))

    summaries = {}
    outcomes = {}
    reference = [r for r in reserve if r['id'] in calibration]
    for variant in VARIANTS:
        path = args.output/(variant+'.axen')
        shutil.copyfile(args.parent, path)
        fit_seconds = 0
        if variant != 'initial':
            student = build['Process']('scoped', path)
            # The command writes a new checkpoint and deliberately refuses overwrite.
            path.rename(args.output/(variant+'-parent.axen'))
            start = time.perf_counter()
            try:
                for order in orders:
                    for from_scone, index in order:
                        if from_scone:
                            row = train[index]
                            y = targets[row['id']][variant]
                            op = 'learn_distribution'
                            target = dict(target=[y, 1-y, 0])
                        else:
                            row = replay[index]
                            op, target = 'learn', dict(label=row['label'])
                        result = student.q(op, premise=row['premise'], hypothesis=row['hypothesis'], **target)
                        if result != {'ok': True}:
                            raise ValueError(result)
                if student.q('save') != {'ok': True}:
                    raise RuntimeError('Checkpoint rejected')
                fit_seconds = time.perf_counter()-start
            finally:
                student.close()
            (args.output/(variant+'-parent.axen')).unlink()

        student = build['Process']('scoped', path)
        try:
            development = predict(student, dev, True)
            external = predict(student, reserve, True)
            retained = predict(student, retention, False)
            repeated = predict(student, reserve[:24], True)
        finally:
            student.close()
        if [r['p'] for r in repeated] != [r['p'] for r in external[:24]]:
            raise ValueError('Non-deterministic checkpoint inference')
        ids = {r['id'] for r in reference}
        timings = sorted(r['us'] for r in external)
        summary = dict(dev=binary_metrics(development), reserve=binary_metrics(external),
                       reference=binary_metrics([r for r in external if r['id'] in ids]),
                       retention=dict(n=len(retained), correct=sum(r['correct'] for r in retained)),
                       latency_us=dict(p50=statistics.median(timings), p95=timings[math.ceil(.95*len(timings))-1]),
                       fit_seconds=fit_seconds, bytes=path.stat().st_size, checkpoint=digest(path))
        outcomes[variant] = external
        summaries[variant] = summary
        write(args.output/(variant+'.json'), dict(development=development, reserve=external, retention=retained))
        print(json.dumps(dict(variant=variant, **summary)), flush=True)

    teacher_results = []
    for row in reference:
        p = calibration[row['id']]
        teacher_results.append(dict(**row, p=p, correct=p is not None and int(p >= .5) == row['label']))
    controls = {variant: paired_groups(outcomes[variant], outcomes['verified'])
                for variant in VARIANTS if variant != 'verified'}
    report = dict(results=summaries, teacher_reference=binary_metrics(teacher_results),
                  verified_minus=controls, teacher_verified=teacher_gated)
    write(args.output/'report.json', report)
    print(json.dumps(dict(teacher=report['teacher_reference'], verified_minus=controls,
                          report_sha256=digest(args.output/'report.json'))), flush=True)


if __name__ == '__main__':
    main()
