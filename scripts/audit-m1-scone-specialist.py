"""Evaluate a separate lexical projection specialist and verified teacher ensemble."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import runpy
import statistics
import time


SEED = 60271
EPOCHS = 8
VARIANTS = ('scoped-gold', 'projected-gold', 'projected-sham', 'projected-consensus')


def module(name):
    return runpy.run_path(str(Path(__file__).with_name(f'audit-m1-{name}.py')))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('teacher_a', type=Path)
    cli.add_argument('teacher_b', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()

    previous = module('scone-distillation')
    data = module('scone-teacher')
    native = module('entailment')
    digest, write = previous['digest'], previous['write']
    key, predict = previous['key'], previous['predict']
    teacher_scores, binary_metrics = previous['teacher_scores'], previous['binary_metrics']
    filenames = ('train.json', 'dev.json', 'reserve.json',
                 'teacher-inputs.json', 'teacher-reference-inputs.json')
    freezes = [json.loads((root/'freeze.json').read_bytes())
               for root in (args.teacher_a, args.teacher_b)]
    if freezes[0]['model'] == freezes[1]['model']:
        raise ValueError('Expected two distinct teacher files')
    for path, freeze in zip((args.teacher_a, args.teacher_b), freezes, strict=True):
        if any(digest(path/name) != freeze['file_hashes'][name] for name in filenames):
            raise ValueError('Frozen inputs changed')
    if freezes[0]['file_hashes'] != freezes[1]['file_hashes']:
        raise ValueError('Teachers did not receive identical prompts')

    stable = args.teacher_a
    seed_rows, development, original_reserve = (
        json.loads((stable/name).read_bytes()) for name in filenames[:3])
    teacher_files = [path/'teacher-train.jsonl' for path in (args.teacher_a, args.teacher_b)]
    signals = [teacher_scores(path, (r['id'] for r in seed_rows)) for path in teacher_files]
    bank, original = data['load'](args.source, 'train')
    known_groups = {r['group'] for r in seed_rows+development}
    locked = {key(r) for r in seed_rows+development+original_reserve}
    # Build an additional reserve only from contrast groups unused in the first experiment.
    candidates = [g for g in sorted(bank) if g not in known_groups
                  and all(key(r) not in locked for r in bank[g])]
    rng = random.Random(SEED)
    reserve_ids = rng.sample(candidates, 96)
    independent = [r for g in reserve_ids for r in bank[g]]
    locked.update(key(r) for r in independent)
    reserved_base = {original[g] for g in reserve_ids}
    extra = [r for g in candidates if g not in reserve_ids and original[g] not in reserved_base
             and all(key(v) not in locked for v in bank[g]) for r in bank[g]]
    train = seed_rows + extra

    consensus = {}
    for r in seed_rows:
        name, label = r['id'], r['label']
        values = [teacher[name] for teacher in signals]
        if all(p is not None and int(p >= .5) == label for p in values):
            consensus[name] = .65*label + .35*statistics.mean(values)
    # Control the mass, class and actual values of the soft signal.
    permuted = {}
    within_label = defaultdict(list)
    for r in seed_rows:
        within_label[r['label']].append(r['id'])
    for label, ids in within_label.items():
        values = [consensus.get(name, label) for name in ids]
        rng.shuffle(values)
        permuted.update(zip(ids, values, strict=True))

    args.output.mkdir()
    write(args.output/'reserve.json', independent)
    write(args.output/'manifest.json', dict(teachers=freezes,
          teacher_signals=[digest(p) for p in teacher_files], seed=SEED, epochs=EPOCHS,
          executable=digest(native['EXE']), script=digest(Path(__file__)), variants=VARIANTS,
          additional_reserve=digest(args.output/'reserve.json'), training_ids=[r['id'] for r in train],
          agreed=len(consensus)))

    results = {}
    predictions = {}
    for variant in VARIANTS:
        mode, regime = variant.split('-', 1)
        targets = {'consensus': consensus, 'sham': permuted}.get(regime, {})
        artifact = args.output/(variant+'.axen')
        student = native['Process'](mode, artifact)
        start = time.perf_counter()
        try:
            for epoch in range(EPOCHS):
                rows = train.copy()
                random.Random(SEED+epoch).shuffle(rows)
                for r in rows:
                    y = targets.get(r['id'], r['label'])
                    response = student.q('learn_distribution', premise=r['premise'],
                                         hypothesis=r['hypothesis'], target=[y, 1-y, 0])
                    if response != {'ok': True}:
                        raise ValueError(response)
            if student.q('save') != {'ok': True}:
                raise RuntimeError('Checkpoint rejected')
        finally:
            student.close()
        elapsed = time.perf_counter()-start
        student = native['Process'](mode, artifact)
        try:
            scores = {name: predict(student, rows, True) for name, rows in (
                ('dev', development), ('official', original_reserve), ('additional', independent))}
        finally:
            student.close()
        predictions[variant] = scores
        write(args.output/(variant+'.json'), scores)
        result = {split: binary_metrics(rows) for split, rows in scores.items()}
        result.update(seconds=elapsed, bytes=artifact.stat().st_size, checkpoint=digest(artifact))
        results[variant] = result
        print(json.dumps(dict(variant=variant, **result)), flush=True)

    comparisons = {}
    for old, new in (('scoped-gold', 'projected-gold'), ('projected-gold', 'projected-consensus'),
                     ('projected-sham', 'projected-consensus')):
        comparisons[f'{new}_minus_{old}'] = {split: previous['paired_groups'](
            predictions[old][split], predictions[new][split]) for split in ('official', 'additional')}
    report = dict(results=results, comparisons=comparisons, agreed=len(consensus), training=len(train))
    write(args.output/'report.json', report)
    print(json.dumps(dict(comparisons=comparisons, report=digest(args.output/'report.json'))), flush=True)


if __name__ == '__main__':
    main()
