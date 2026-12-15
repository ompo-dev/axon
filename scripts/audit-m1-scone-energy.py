"""Measure native and teacher ScoNe scoring with the package-level RAPL counter."""

import argparse
import json
from pathlib import Path
import runpy
import statistics


REPEATS = 768


def module(name):
    return runpy.run_path(str(Path(__file__).with_name(f'audit-m1-{name}.py')))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('protocol', type=Path)
    cli.add_argument('student', type=Path)
    cli.add_argument('server', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    current = module('current-qwen')
    energy = module('recipient-energy')
    request = module('local-llm')['request']
    audit = module('scone-distillation')
    digest = current['digest']
    reference = json.loads((args.protocol/'teacher-reference-inputs.json').read_bytes())
    gold = {r['id']: r for r in json.loads((args.protocol/'reserve.json').read_bytes())}
    model, sha = current['MODELS']['qwen3.5-0.8b']
    freeze = json.loads((args.protocol/'freeze.json').read_bytes())
    if (digest(model) != sha or digest(args.server) != freeze['server']
            or digest(args.protocol/'teacher-reference-inputs.json') != freeze['file_hashes']['teacher-reference-inputs.json']):
        raise ValueError('Reference input or runtime changed')
    args.output.mkdir()
    audit['write'](args.output/'manifest.json', dict(reference=digest(args.protocol/'freeze.json'),
                   student=digest(args.student), script=digest(Path(__file__)),
                   server=freeze['server'], model=sha, repeats=REPEATS))
    roles = module('entailment')
    student = roles['Process']('scoped', args.student)

    def score_student(repeats):
        return sum(r['correct'] for _ in range(repeats)
                   for r in audit['predict'](student, [gold[v['id']] for v in reference], True))

    def score_teacher(port, prompts):
        codes = [request(port,'tokenize',dict(content=letter,add_special=False))['tokens'][0]
                 for letter in 'AB']
        hits = 0
        for v in prompts:
            r = request(port,'completion',dict(prompt=v['prompt'],n_predict=1,temperature=2,
                n_probs=32,post_sampling_probs=True,top_k=0,top_p=1,min_p=0,
                logit_bias=[[i,8] for i in codes],cache_prompt=True,seed=freeze['seed'],
                grammar=current['grammar']('AB')))
            probs = {p['token']:p['prob'] for p in r['completion_probabilities'][0]['top_probs']}
            hits += int(probs[v['yes']] >= probs[v['no']]) == gold[v['id']]['label']
        return hits

    records = []
    try:
        with energy['teacher'](args.server, model, args.output/'qwen.log') as port, energy['meter']() as sample:
            score_student(1)
            score_teacher(port, reference[:2])
            for order in (('axon','qwen'),('qwen','axon'),('axon','qwen')):
                for name in order:
                    if name == 'axon':
                        row = energy['measure'](sample, lambda: score_student(REPEATS), len(reference)*REPEATS)
                    else:
                        row = energy['measure'](sample, lambda: score_teacher(port,reference), len(reference))
                    records.append(dict(engine=name, **row))
                    print(json.dumps(records[-1]), flush=True)
    finally:
        student.close()
    summary = {name: dict(
        counter_per_query=statistics.median(r['energy_counter_per_query'] for r in records if r['engine']==name),
        milliseconds_per_query=statistics.median(1000*r['wall_seconds']/r['queries'] for r in records if r['engine']==name))
        for name in ('axon','qwen')}
    audit['write'](args.output/'report.json', dict(summary=summary, measurements=records))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
