"""Replay the frozen QuAC candidate through scoped memory and the native session."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time


def load(file):
    spec = importlib.util.spec_from_file_location(file, Path(__file__).with_name(file + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


q = load('audit-m1-quac-transfer')
a = load('audit-m1-integrated-session')
f = q.frontier


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--campaign', type=Path, required=True)
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    assert f.digest(args.source) == f.SOURCE_SHA
    manifest = json.loads((args.campaign / 'inputs.json').read_bytes())
    models = json.loads((args.campaign / 'models.json').read_bytes())
    native = json.loads((args.campaign / 'native.json').read_bytes())
    bank = args.campaign / 'extended.axsr'
    assert f.digest(bank) == models['extended']['hash']
    expected = {r['id']: r for r in native if r['mode'] == 'extended'}
    articles = q.articles(json.loads(args.source.read_bytes()), set(), set())
    by_id = {row['id']: row for group in articles.values() for row in group}
    os.environ.update(AXON_SPAN_READER_PATH=str(bank.resolve()),
                      AXON_SPAN_MIN_MARGIN=str(models['extended']['threshold']),
                      AXON_SCOPED_RETRIEVAL_CACHE='1')
    os.environ.pop('AXON_GRAPH_PATH', None)
    os.environ.pop('AXON_FRAME_PATH', None)
    p = a.Process(scope=9999)
    results = []
    try:
        for entry in manifest['reserve']:
            row = by_id[entry['id']]
            assert entry['input_sha'] == f.hashlib.sha256(
                '\0'.join(row[k] for k in ('question', 'history', 'text')).encode()).hexdigest()
            assert p.q('reset') == {'ok': True}
            p.observe('source', row['text'], session=3, speaker='author')
            fields = dict(scope=3, speaker='author', question=row['question'], history=row['history'], k=1)
            start = time.perf_counter_ns()
            answer = p.q('ask', **fields)
            elapsed_us = (time.perf_counter_ns() - start) / 1000
            assert p.q('ask', **dict(fields, scope=2))['kind'] == 'unknown'
            assert p.q('ask', **dict(fields, speaker='other'))['kind'] == 'unknown'
            value = 'unknown'
            if answer['kind'] == 'span_candidate':
                assert answer['observation']['id'] == 'source'
                assert answer['observation']['text'] == row['text']
                span = answer['span']
                value = span['text']
                assert row['text'].encode()[span['start']:span['end']].decode() == value
                assert value == expected[row['id']]['answer']
            results.append(f.scored('integrated-v4', 'quac', row, value, elapsed_us, kind=answer['kind']))
    finally:
        p.close()
    report = dict(scopes=2*len(results), standalone_parity=sum(
        r['answer'] == expected[r['id']]['answer'] for r in results),
        summary=f.summarize(results), records=results,
        sources={'manifest': f.digest(args.campaign / 'inputs.json'), 'model': f.digest(bank)})
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}), flush=True)
    print('receipt', f.save(args.output, report), flush=True)


if __name__ == '__main__':
    main()
