"""Paired bootstrap intervals grouped by QuAC article."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import random


spec = importlib.util.spec_from_file_location(
    'frontier', Path(__file__).with_name('audit-m1-reader-frontier.py'))
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)
REPLICATES = 4000
SEED = 801431


def compare(base, candidate, metric):
    overlap = sorted(base.keys() & candidate.keys())
    assert overlap
    grouped = defaultdict(list)
    for case in overlap:
        a, b = base[case], candidate[case]
        assert a['story'] == b['story'] and a['references'] == b['references']
        grouped[a['story']].append(b[metric] - a[metric])
    groups = [(sum(g), len(g)) for g in grouped.values()]
    rng = random.Random(SEED)
    diffs = []
    for _ in range(REPLICATES):
        rows = rng.choices(groups, k=len(groups))
        diffs.append(sum(v for v, _ in rows) / sum(n for _, n in rows))
    diffs.sort()
    return dict(n=len(overlap), articles=len(groups), delta=sum(v for v, _ in groups)/len(overlap),
                ci95=[diffs[int(REPLICATES * .025)], diffs[int(REPLICATES * .975) - 1]])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    rs = json.loads(args.input.read_bytes())['records']
    by_mode = defaultdict(dict)
    for r in rs:
        bucket = by_mode[r['mode']]
        assert r['id'] not in bucket
        bucket[r['id']] = r
    output = {}
    for baseline in ('short', 'literal-sentence', 'qwen-0.6b'):
        output[baseline] = {
            label: {
                metric: compare({i: r for i, r in by_mode[baseline].items()
                                 if impossible is None or r['impossible'] == impossible},
                                by_mode['extended'], metric)
                for metric in ('f1', 'exact') if baseline != 'literal-sentence' or metric == 'f1'}
            for label, impossible in [('all', None), ('answerable', False), ('impossible', True)]
        }
    detail = dict(input_sha256=f.digest(args.input), seed=SEED, replicates=REPLICATES,
                  center='extended minus baseline', samples=output)
    print(json.dumps(detail), flush=True)
    print('receipt', f.save(args.output, detail), flush=True)


if __name__ == '__main__':
    main()
