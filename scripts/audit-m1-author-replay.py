"""Replay frozen relation passages with unrelated authors and foreign sessions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('assertions required')
    module = runpy.run_path(str(Path(__file__).with_name('audit-m1-integrated-session.py')))
    process = module['Process']
    exe = args.baseline or module['EXE']
    process.__init__.__globals__['EXE'] = exe
    source = module['ROOT'] / 'relations-v2/records.json'
    cases = json.loads(source.read_bytes())
    assert len(cases) == 3999
    for key in list(os.environ):
        if key.startswith('AXON_'):
            del os.environ[key]
    with args.output.open('x', encoding='utf8') as out:
        for mode in (0, 1):
            os.environ['AXON_EVIDENCE_ARBITRATION'] = str(mode)
            os.environ['AXON_SCOPED_RETRIEVAL_CACHE'] = '1'
            p = process()
            passed = denied = 0
            try:
                for i, case in enumerate(cases):
                    assert p.q('reset')['ok']
                    p.observe('alien', 'Unrecognized event qxzarchive.', speaker='b')
                    ids = []
                    for j, line in enumerate(case['passage'].splitlines()):
                        ids.append(str(j))
                        p.observe(ids[-1], line, speaker='a')
                    p.observe('foreign', 'Mary moved to the office.', session=2, speaker='a')
                    q = case['question']
                    ans = p.ask(q, speaker='a')
                    other = p.ask(q, speaker='absent')
                    exact = ans.get('value') == case['answer']
                    if case['kind'] == 'list':
                        exact = sorted(ans.get('value', '').split(',')) == sorted(case['answer'].split(','))
                    passed += int(ans['kind'] == 'derived' and exact and ans['observations'] == ids)
                    denied += int(other['kind'] == 'unknown')
                    print(json.dumps([mode, i, ans, other]), file=out)
                print(json.dumps(dict(arbitration=mode, cases=len(cases), correct=passed, isolated=denied,
                    binary=hashlib.sha256(exe.read_bytes()).hexdigest(), corpus=hashlib.sha256(source.read_bytes()).hexdigest())), flush=True)
                if not args.baseline:
                    assert passed == denied == len(cases)
            finally:
                p.close()

if __name__ == '__main__':
    main()
