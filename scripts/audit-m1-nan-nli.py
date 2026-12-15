"""Train the aligned and scoped NLI modes on SICK, then replay NaN-NLI once."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import runpy

NAN_SHA = '533cd0a169662834a5bcbb6c064472e52b549424f43164cd7eabc087bfd6e89c'
MODES = ('aligned', 'scoped')


def save(path, value):
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args=parser.parse_args()
    raw=args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=NAN_SHA:
        raise ValueError('expected the pinned NaN-NLI file')
    baseline=runpy.run_path(str(Path(__file__).with_name('audit-m1-entailment.py')))
    loaded=baseline['load']()
    train,dev=loaded['TRAIN'],loaded['TRIAL']
    labels=baseline['LABELS']
    def pair(row):
        return tuple(sorted(' '.join(row[k].casefold().split()) for k in ('premise','hypothesis')))
    excluded_pairs={pair(r) for r in train+dev}
    external=[]
    for i,r in enumerate(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))):
        if pair(r) not in excluded_pairs:
            external.append(dict(id=str(i),premise=r['premise'],hypothesis=r['hypothesis'],
                group='nan-nli',subcase=r['Construction'],label=labels[r['label'].upper()]))
    args.out.mkdir()
    save(args.out/'freeze.json',dict(source=NAN_SHA,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        binary=hashlib.sha256(baseline['EXE'].read_bytes()).hexdigest(),epochs=8,seed=371912,
        train=[r['id'] for r in train],dev=[r['id'] for r in dev],test=[r['id'] for r in external],
        modes=MODES,excluded=258-len(external),license='CC BY-SA 4.0'))
    metrics={}
    for mode in MODES:
        path=args.out/(mode+'.axen')
        p=baseline['Process'](mode,path)
        try:
            learned=0
            for epoch in range(8):
                rows=train.copy()
                random.Random(371912+epoch).shuffle(rows)
                for r in rows:
                    response=p.q('learn',premise=r['premise'],hypothesis=r['hypothesis'],label=r['label'])
                    learned+=int(response.get('ok') is True)
            if p.q('save') != {'ok':True}:
                raise ValueError('checkpoint')
        finally:
            p.close()
        p=baseline['Process'](mode,path)
        try:
            def run(cases):
                return baseline['infer'](p,cases)
            calibration=run(dev)
            threshold=baseline['select'](calibration)
            dev_stats=baseline['stats'](calibration)
            sick=run(loaded['TEST'])
            ext=run(external)
        finally:
            p.close()
        groups={k:baseline['stats']([r for r in ext if r['subcase']==k])
                for k in sorted({r['subcase'] for r in ext})}
        metrics[mode]=dict(train=learned,dev=dev_stats,sick=baseline['stats'](sick),
            external=baseline['stats'](ext),selective=baseline['stats'](ext,threshold),threshold=threshold,
            groups=groups,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        save(args.out/(mode+'-predictions.json'),dict(dev=calibration,sick=sick,external=ext))
        print(json.dumps(dict(mode=mode,learned=learned,dev=dev_stats['correct'],
            sick=metrics[mode]['sick']['correct'],external=metrics[mode]['external']['correct'],
            external_total=len(ext),coverage=metrics[mode]['selective']['coverage'])),flush=True)
    counts=Counter(r['label'] for r in external)
    metrics['constant']={'n':len(external),'correct':max(counts.values())}
    save(args.out/'report.json',metrics)


if __name__=='__main__':
    main()
