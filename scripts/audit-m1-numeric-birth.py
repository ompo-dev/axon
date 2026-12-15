"""Prospective regression of the numeric genome on the existing M1 v4 curriculum.
The parent records a private balance. A second process is born only from the
number and must start ignorant, then handle all original CSV/context requests.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True)

def read(path):
    return json.loads(path.read_bytes())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run = args.campaign.resolve()
    out = args.output.resolve()
    out.mkdir()
    evidence = out / 'retention-portability'
    evidence.mkdir()
    exe = run / 'candidate.exe'
    number = run / 'trained/structural.axnum'
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    freeze = read(run / 'freeze.json')
    if sha(exe) != freeze['binary_sha256'] or sha(number) != read(run / 'model-freeze.json')['number_sha256']:
        raise ValueError('candidate changed')
    if sha(number) != 'f08596267d0a7bb24f99ddd4b4fefbd2650de4876623c0f17510a77181f80c82':
        raise ValueError('expected historical v4 number')
    for file, digest in freeze['files'].items():
        if sha(run / file) != digest:
            raise ValueError(file)
    inputs, expected = [], []
    cases = read(run / 'cases.json')
    if len(cases) != 64:
        raise ValueError('expected v4 campaign')
    for i, case in enumerate(cases):
        payload = read(run / case['input'])
        refs = read(run / case['answer'])
        if len(refs) != 14 or case['measurement'] != 'winner-amount':
            raise ValueError(case)
        private = payload['turns'][2]
        cid = f'birth-{i}'
        inputs.append(dict(id=cid, family='numeric-birth', payload=dict(
            csv=(run / case['csv']).read_text(), parent=private, child=payload,
            file=read(run / case['file']))))
        expected.append(dict(id=cid, result=dict(parent=refs[2], child=refs, winner=case['winner'])))
    candidate = dict(exe=sha(exe), number=sha(number), runner=sha(Path(__file__)),
                     source_freeze=sha(run / 'freeze.json'))
    for name, data in [('inputs', inputs), ('expected', expected), ('candidate', candidate)]:
        save(evidence / (name + '.json'), data)
    contract = ROOT / 'evals/protocols/m1-completion-v1.json'
    save(evidence / 'freeze.json', dict(revision=revision, protocol_sha256=sha(contract),
        scope_reviewed=True, sources=[dict(license='MIT', url=
        f'https://github.com/ompo-dev/axon/blob/{revision}/scripts/benchmark-m1-data-context.mjs')],
        sha256={k: sha(evidence / (k + '.json')) for k in ['inputs', 'expected', 'candidate']}))
    outputs = []
    for row in read(evidence / 'inputs.json'):
        work = out / row['id']
        work.mkdir()
        data = row['payload']
        child = data['child']
        csv = child['files']['dados']['csv']
        if Path(csv).name != csv or data['file']['csv'] != csv:
            raise ValueError(csv)
        (work / csv).write_text(data['csv'], encoding='utf8', newline='')
        def execute(name, request, command='session-batch'):
            path = work / (name + '.json')
            save(path, request)
            receipt = work / (name + '-output.json')
            summary = json.loads(subprocess.check_output([exe, command, number,
                work / (name + '-birth'), path, receipt], cwd=work, timeout=30))
            save(work / (name + '-summary.json'), summary)
            if not summary['seed_unchanged'] or sha(number) != candidate['number']:
                raise ValueError('mutated genome')
            if command == 'file-request':
                if summary['teacher_queries'] or summary['status'] != 'answer':
                    raise ValueError(summary)
                return summary['actual']
            if summary['training_required'] or summary['denied_queries']:
                raise ValueError(summary)
            results = []
            for t, r in zip(request['turns'], read(receipt), strict=True):
                if r['id'] != t['id'] or r['text'] != t['text'] or r['error']:
                    raise ValueError(r)
                a = r['actual']
                results.append(dict(id=r['id'], status=a['status'], value=a.get('value'),
                    inputs=a.get('inputs', []), evidence=len(a['evidence'])))
            return results
        parent = execute('parent', dict(child, turns=[data['parent']]))[0]
        result = dict(parent=parent, child=execute('child', child),
                      winner=execute('file', data['file'], 'file-request'))
        outputs.append(dict(id=row['id'], result=result))
    save(evidence / 'predictions.json', dict(freeze_sha256=sha(evidence / 'freeze.json'),
                                           outputs=dict(candidate=outputs)))

if __name__ == '__main__':
    main()
