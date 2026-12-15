"""Paired evaluation of the planar shared-index cost and exact obstruction."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import runpy
import statistics
import subprocess
import time


SEED = 993671
FAMILIES = ('segment', 'triangle', 'polygon', 'product', 'restriction')
PER_FAMILY = 12
SYSTEM = (
    'Use the planar shared-index rule. An index with cardinality d contributes half '
    'the perimeter of the convex hull of its sites, multiplied by log2(d). '
    'For collinear sites use the distance between the extreme sites. One distinct '
    'site has zero cost. Add contributions of independent indices. '
    'For a local linear restriction at fixed sites, report A if the target cost '
    'strictly exceeds the source cost and B otherwise. Output the option only.'
)


def build_cases(audit):
    rng = random.Random(SEED)

    def placement(family):
        scale = rng.randrange(1, 9)
        if family == 'segment':
            sites = [(0, 0), (3*scale, 4*scale), (6*scale, 8*scale), (3*scale, 4*scale)]
            width = 10*scale
        elif family == 'triangle':
            sites = [(0, 0), (3*scale, 0), (0, 4*scale), (scale, scale)]
            width = 6*scale
        else:
            w, h = 3*scale, rng.randrange(2, 20)
            sites = [(0, 0), (w, 0), (w, h), (0, h), (1, 1), (0, 1)]
            width = w+h
        a, b = rng.randrange(-35, 35), rng.randrange(-35, 35)
        sx, sy = rng.choice((-1, 1)), rng.choice((-1, 1))
        sites = [[sx*x+a, sy*y+b] for x, y in sites]
        rng.shuffle(sites)
        bits = rng.randrange(1, 7)
        return dict(sites=sites, cardinality=1 << bits), width*bits

    rows = []
    for family in FAMILIES:
        for i in range(PER_FAMILY):
            first, x = placement(family if family in FAMILIES[:3] else FAMILIES[i%3])
            if family == 'restriction':
                # A fixed set of points in source and target. Only index
                # dimensions change, so comparison has an exact oracle.
                extra = (-2, -1, 0, 1, 2, 3)[i%6]
                bits = first['cardinality'].bit_length()-1
                extra = max(-bits, extra)
                target = dict(first, cardinality=1 << (bits+extra))
                query = dict(op='restriction', source=[first], target=[target])
                text = ('Source '+json.dumps([first],separators=(',',':'))
                        +'\nTarget '+json.dumps([target],separators=(',',':'))
                        +'\nIs the restriction ruled out by the cost inequality?')
                answer = 'A' if extra > 0 else 'B'
                expected = 'obstructed' if extra > 0 else 'inconclusive'
                options = ['obstructed', 'inconclusive']
            else:
                indices = [first]
                if family == 'product':
                    second, y = placement(FAMILIES[(i+1)%3])
                    indices.append(second)
                    x += y
                query = dict(op='wire_cost', indices=indices)
                options = [x, x+3, x*2, max(0,x-2)]
                rng.shuffle(options)
                answer = 'ABCD'[options.index(x)]
                expected = x
                text = ('Independent indices '+json.dumps(indices,separators=(',',':'))
                        +'\nWhat is their total cost?\n'
                        +', '.join(f'{c} {v}' for c,v in zip('ABCD',options)))
            rows.append(dict(id=f'{family}-{i}', family=family, query=query, answer=answer,
                             options=options, expected=expected, prompt=audit['chat'](text, SYSTEM)))
    rng.shuffle(rows)
    return rows


def summarize(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record['family']].append(record)
    return {family: dict(n=len(rows), correct=sum(r['correct'] for r in rows),
                         median_ms=statistics.median(r['ms'] for r in rows))
            for family,rows in grouped.items()}


def teachers(audit, path, server, cases):
    energy = audit['module']('recipient-energy')
    request = audit['module']('local-llm')['request']
    report = {}
    for label,(model,digest) in audit['MODELS'].items():
        if audit['digest'](model) != digest:
            raise ValueError(f'Model hash changed {label}')
        results = []
        with energy['teacher'](server,model,path/(label+'.log')) as port:
            with (path/(label+'.jsonl')).open('x',encoding='utf-8') as stream:
                for case in cases:
                    codes = 'AB' if case['family']=='restriction' else 'ABCD'
                    start = time.perf_counter_ns()
                    response = request(port,'completion',dict(prompt=case['prompt'],
                         n_predict=4,temperature=0,seed=SEED,cache_prompt=True,
                         grammar=audit['grammar'](codes)))
                    ms = (time.perf_counter_ns()-start)/1e6
                    got = response['content'].strip()
                    row = dict(id=case['id'],family=case['family'],got=got,ms=ms,
                               correct=got==case['answer'])
                    stream.write(json.dumps(row)+'\n')
                    stream.flush()
                    results.append(row)
        report[label] = summarize(results)
        print(json.dumps(dict(model=label, results=report[label])),flush=True)
    audit['save'](path/'teachers.json',report)


def native(audit, path, exe, cases):
    records = []
    with subprocess.Popen([str(exe.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          text=True,encoding='utf-8') as proc:
        if proc.stdout.readline().strip() != 'READY':
            raise RuntimeError('Native probe failed to start')
        for case in cases:
            start = time.perf_counter_ns()
            proc.stdin.write(json.dumps(case['query'])+'\n')
            proc.stdin.flush()
            got = json.loads(proc.stdout.readline())
            ms = (time.perf_counter_ns()-start)/1e6
            actual = got.get('verdict') if case['family']=='restriction' else got.get('total')
            correct = (actual==case['expected'] if case['family']=='restriction'
                       else actual is not None and math.isclose(actual,case['expected'],abs_tol=1e-9))
            records.append(dict(id=case['id'],family=case['family'],got=got,ms=ms,correct=correct))
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError('Native probe failed')
    audit['save'](path/'native.json',dict(executable=audit['digest'](exe),
                  results=summarize(records),records=records))
    print(json.dumps(dict(model='axon',results=summarize(records))),flush=True)
    if not all(r['correct'] for r in records):
        raise ValueError('Native analytic oracle mismatch')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    stages = p.add_mutually_exclusive_group(required=True)
    stages.add_argument('--server',type=Path)
    stages.add_argument('--probe',type=Path)
    args = p.parse_args()
    audit = runpy.run_path(str(Path(__file__).with_name('audit-m1-current-qwen.py')))
    path = args.output
    if args.server:
        path.mkdir()
        cases = build_cases(audit)
        audit['save'](path/'cases.json',cases)
        audit['save'](path/'manifest.json',dict(seed=SEED,cases=audit['digest'](path/'cases.json'),
            script=audit['digest'](Path(__file__)),server=audit['digest'](args.server),
            teachers={key:value[1] for key,value in audit['MODELS'].items()}))
        teachers(audit,path,args.server,cases)
    else:
        receipt = audit['read'](path/'manifest.json')
        if audit['digest'](path/'cases.json') != receipt['cases']:
            raise ValueError('Frozen cases changed')
        native(audit,path,args.probe,audit['read'](path/'cases.json'))


if __name__=='__main__':
    main()
