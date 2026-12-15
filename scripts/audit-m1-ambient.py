"""Measure calibrated ambiguity on AmbiEnt without exposing readings to AXON.

Human-curated examples and their linguist disambiguations are scored separately
from the dataset's generated examples. The dev split sets thresholds only.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import runpy

SHA = {
    'dev': '741e83507c4f9f2d3e8ea3884f5f6f457d478ec3d3d055881d9ec784104d7c0d',
    'test': 'f31fa1f24307ae6c4b4b25da1c0aae2193ccbe14252928c279fc909c950540df',
}


def norm(text):
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def expand(rows):
    for row in rows:
        labels = row['labels'].split(', ')
        family = 'curated' if str(row['id']).endswith('_c') else 'generated'
        yield dict(id=str(row['id']), premise=row['premise'], hypothesis=row['hypothesis'],
                   family=family, ambiguity=len(set(labels)) > 1, origin='original')
        if family == 'curated':
            for i, reading in enumerate(row['disambiguations']):
                yield dict(id=f"{row['id']}.{i}", premise=reading['premise'],
                           hypothesis=reading['hypothesis'], ambiguity=False,
                           family=family, origin='reading')


def metrics(rows, pred):
    tp = sum(r['ambiguity'] and p for r, p in zip(rows, pred, strict=True))
    tn = sum(not r['ambiguity'] and not p for r, p in zip(rows, pred, strict=True))
    pos = sum(r['ambiguity'] for r in rows)
    neg = len(rows) - pos
    return dict(n=len(rows), positive=pos, tp=tp, tn=tn, exact=tp+tn,
                balanced=.5*(tp/pos+tn/neg) if pos and neg else None)


def threshold(rows, key):
    choices = [i/100 for i in range(101)]
    return max(choices, key=lambda t: (metrics(rows, [r[key] >= t for r in rows])['balanced'], t))


def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    module = runpy.run_path(str(Path(__file__).with_name('audit-m1-entailment.py')))
    root = module['ROOT']
    modes = ['lexical', 'ordered', 'angular']
    splits = {}
    for part, digest in SHA.items():
        raw = (args.data / (part + '.jsonl')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(part)
        splits[part] = list(expand(map(json.loads, raw.splitlines())))
    dev_pairs = {tuple(sorted((norm(r['premise']), norm(r['hypothesis'])))) for r in splits['dev']}
    excludes = 0
    test = []
    for r in splits['test']:
        pair = tuple(sorted((norm(r['premise']), norm(r['hypothesis']))))
        if pair in dev_pairs:
            excludes += 1
        else:
            test.append(r)
    splits['test'] = test
    args.output.mkdir()
    save(args.output/'freeze.json', dict(datasets=SHA, exact_pair_exclusions=excludes,
        checkpoint={mode:hashlib.sha256((root/(mode+'.axen')).read_bytes()).hexdigest() for mode in modes},
        exe=hashlib.sha256(module['EXE'].read_bytes()).hexdigest(),
        runner=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ids={k:[r['id'] for r in rr] for k,rr in splits.items()}))
    for rows in splits.values():
        for r in rows:
            a, b = set(norm(r['premise'])), set(norm(r['hypothesis']))
            r['jaccard'] = len(a & b)/max(1,len(a | b))
    for mode in modes:
        process = module['Process'](mode, root/(mode+'.axen'))
        try:
            for rows in splits.values():
                for r in rows:
                    v = process.q('predict', premise=r['premise'], hypothesis=r['hypothesis'])
                    proposal = v.get('proposal')
                    if proposal is None:
                        r[mode] = 1.
                    else:
                        top, second, _ = sorted(proposal['probabilities'], reverse=True)
                        r[mode] = 1-(top-second)
        finally:
            process.close()
    cut = {k:threshold(splits['dev'],k) for k in [*modes, 'jaccard']}
    report = {}
    for family in ('all', 'curated', 'generated'):
        rows = [r for r in test if family=='all' or r['family']==family]
        report[family] = {k:metrics(rows,[r[k]>=t for r in rows]) for k,t in cut.items()}
        report[family]['always-clear'] = metrics(rows,[False]*len(rows))
        report[family]['always-ambiguous'] = metrics(rows,[True]*len(rows))
    save(args.output/'calibration.json', dict(thresholds=cut, rows=splits['dev']))
    save(args.output/'outcomes.json', test)
    save(args.output/'report.json', report)
    print(json.dumps(report), flush=True)

if __name__ == '__main__':
    main()
