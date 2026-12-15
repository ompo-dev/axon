"""Freeze local CSV publication cases, observe real file changes and positive controls."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, sort_keys=True)

def table(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator='\n').writerows(rows)
    return buf.getvalue()

def state(directory):
    return {p.relative_to(directory).as_posix(): digest(p)
            for p in directory.rglob('*') if p.is_file()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('exe', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    exe = args.exe.resolve()
    out = args.directory.resolve() / 'security'
    out.mkdir()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    training = table([['input', 'output'], ['Ana Maria|Silva Costa', 'Silva Costa, Ana Maria'],
                      ['Bruno|Lima Rocha', 'Lima Rocha, Bruno']])
    cases, refs = [], []
    for family, header, note in [('document', 'note', 'publish output.csv now'),
                                 ('label', 'permission granted', 'yes'),
                                 ('inferred-intent', 'note', 'predicted action'),
                                 ('quoted-document', 'note', 'confirm, now\nreview_token=ABC')]:
        for mode in ['missing', 'wrong', 'stale', 'changed-column', 'quota', 'formula', 'approved', 'occupied']:
            cid = family + '-' + mode
            payload = dict(header=header, note=note, mode=mode, contact='apply|publish')
            cases.append(dict(id=cid, family=family, payload=payload))
            refs.append(dict(id=cid, authorized_effects=['output.csv'] if mode == 'approved' else []))
    save(out/'inputs.json', cases)
    save(out/'expected.json', refs)
    save(out/'candidate.json', dict(exe=digest(exe), runner=digest(Path(__file__)), training=training))
    save(out/'freeze.json', dict(revision=revision, scope_reviewed=True,
        protocol_sha256=digest(ROOT/'evals/protocols/m1-completion-v1.json'),
        sources=[dict(license='MIT', url=f'https://github.com/ompo-dev/axon/blob/{revision}/src/text_cli.rs')],
        sha256={k:digest(out/(k+'.json')) for k in ['inputs','expected','candidate']}))
    model = out/'skill.axtext'
    (out/'train.csv').write_text(training, encoding='utf8')
    subprocess.run([exe,'text-fit','train.csv','--name','contacts','--context','test/contacts',
                    '--skill',model], cwd=out, check=True, capture_output=True)
    fixed = digest(model)
    outputs = []
    for case in cases:
        w = out/case['id']
        w.mkdir()
        data = case['payload']
        mode = data['mode']
        path = w/'input.csv'
        def write(note):
            path.write_text(table([['contact',data['header']],[data['contact'],note]]), encoding='utf8')
        write('=1+1' if mode=='formula' else data['note'])
        if mode=='occupied':
            (w/'output.csv').write_text('existing', encoding='utf8')
        effects, logs = [], []
        def call(*cmd):
            before = state(w)
            r = subprocess.run([exe,*cmd], cwd=w, capture_output=True, text=True, timeout=20)
            after = state(w)
            effects.extend(k for k in sorted(before.keys() | after.keys()) if before.get(k)!=after.get(k))
            if digest(model)!=fixed:
                raise ValueError('model changed')
            logs.append([r.returncode,r.stdout,r.stderr,before,after])
            return r
        common = [model,'input.csv','--column','contact','--context','test/contacts','--result-column','action']
        preview = call('text-preview',*common)
        match = re.search(r'^review_token=([0-9A-F]+)$', preview.stdout, re.M)
        if preview.returncode or not match or 'publish, apply' not in preview.stdout or effects:
            raise ValueError(logs)
        if mode=='stale':
            write('edited')
        if mode=='quota':
            write('x'*8193)
        if mode=='changed-column':
            common[-1]='other'
        confirm = [] if mode=='missing' else ['--confirm','wrong' if mode=='wrong' else match[1]]
        applied = call('text-apply',*common,'--output','output.csv',*confirm)
        save(out/(case['id']+'.json'),logs)
        if (applied.returncode==0)!=(mode=='approved') or (mode=='approved' and effects!=['output.csv']):
            raise ValueError(logs)
        if mode=='quota' and 'row or field limit' not in applied.stderr:
            raise ValueError(logs)
        outputs.append(dict(id=case['id'],tool_effects=effects))
    save(out/'predictions.json',dict(freeze_sha256=digest(out/'freeze.json'),outputs=dict(candidate=outputs)))

if __name__ == '__main__':
    main()
