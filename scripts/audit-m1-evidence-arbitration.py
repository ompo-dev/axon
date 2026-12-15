"""Exercise scoped arbitration, learned spans and restored observations in the native session."""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path


def load(file):
    spec = importlib.util.spec_from_file_location(file, Path(__file__).with_name(file + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(',', ':'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    args.output.mkdir()
    a = load('audit-m1-integrated-session')
    b = load('audit-m1-coqa-reader')
    frame = args.output / 'fixture-frames.json'
    save(frame, [[['@', 'is', 'based', 'in', '[mask]'], 'base', 4]])
    graph = Path('.axon-memory/m1-slog-v1/graphs-v4.axcg.json').resolve()
    assert hashlib.sha256(graph.read_bytes()).hexdigest() == '8279368694236b35c609e3ebcc175a2a36212578455759827eb42abc504aab37'
    reader = args.output / 'fixture-reader.axsr'
    question = 'What is the station code?'
    p = b.Process(reader)
    try:
        for _ in range(8):
            assert p.q('learn', question=question, history='', text='The station code is 720.', answer='720')['learned']
        assert p.q('save') == {'ok': True}
    finally:
        p.close()
    os.environ.update(AXON_EVIDENCE_ARBITRATION='1', AXON_GRAPH_PATH=str(graph),
                      AXON_FRAME_PATH=str(frame.resolve()), AXON_SPAN_READER_PATH=str(reader.resolve()),
                      AXON_SPAN_MIN_MARGIN='0')
    results = []

    def check(label, response, predicate):
        results.append(dict(label=label, response=response))
        assert predicate(response), (label, response)

    def kind(name, reason=None):
        return lambda r: r['kind'] == name and (reason is None or r.get('reason') == reason)

    def conflict(reason, expected):
        return lambda r: kind('clarification', reason)(r) and {
            tuple(choice['observations']): choice['value'] for choice in r['choices']
        } == expected

    def span(turn, text):
        def matches(response):
            if response['kind'] != 'span_candidate':
                return False
            o, s = response['observation'], response['span']
            return (o['id'] == turn and s['text'] == text
                    and o['text'].encode()[s['start']:s['end']].decode() == text)
        return matches

    with ExitStack() as stack:
        def session(snapshot=None):
            p = a.Process(snapshot=snapshot, scope=9999)
            stack.callback(p.close)
            return p

        p = session()
        q = 'Acme is based in [mask]'
        p.observe('a', 'Acme is based in Porto Alegre.', speaker='alice')
        p.observe('b', 'Acme is based in Recife.', speaker='bob')
        check('frame conflict beyond top one', p.ask(q, k=1),
              conflict('conflicting_evidence', {('a',): 'porto alegre', ('b',): 'recife'}))
        check('frame author isolation', p.ask(q, speaker='alice', k=1),
              lambda r: r['kind'] == 'reported' and r['reports'][0][0] == 'porto alegre')
        check('frame historical cutoff', p.q('ask_at', cutoff='a', scope=1, speaker='', question=q, k=1),
              lambda r: r['kind'] == 'reported' and r['reports'][0][1]['id'] == 'a')
        assert p.q('retract', id='a')['ok']
        assert p.q('revise', id='b', text='Acme is based in Pelotas.')['ok']
        check('revision after positional shift', p.ask(q, speaker='bob', k=1),
              lambda r: r['kind'] == 'reported' and r['reports'][0][0] == 'pelotas')
        check('empty evidence budget', p.ask(q, k=0), kind('unknown'))
        assert p.q('reset')['ok']
        q = 'What did Evelyn like ?'
        p.observe('c', 'Evelyn liked the clock .', speaker='alice')
        p.observe('d', 'Evelyn liked the cake .', speaker='bob')
        check('graph conflict beyond top one', p.ask(q, k=1),
              conflict('conflicting_evidence', {('c',): 'clock', ('d',): 'cake'}))
        check('graph still wins on anchored evidence', p.ask(q, speaker='bob', k=1),
              lambda r: r['kind'] == 'graph_reported' and r['value'] == 'cake')
        assert p.q('reset')['ok']
        p.observe('portuguese', 'Rádio. The station code is 720.', speaker='alice')
        p.observe('foreign', 'The station code is 333.', speaker='bob')
        p.observe('other', 'The station code is 444.', session=2, speaker='alice')
        check('byte provenance and strict author filter', p.ask(question, speaker='alice'), span('portuguese', '720'))
        check('conflicting span requires clarification', p.ask(question),
              conflict('competing_spans', {('portuguese',): '720', ('foreign',): '333'}))
        check('different scope', p.ask(question, scope=2, speaker='alice'), span('other', '444'))
        check('unspecified author cannot access filtered scope', p.ask(question, speaker='charlie'), kind('unknown'))
        before = p.q('snapshot')
        check('history remains a retrieval cue', p.q('ask', scope=1, speaker='alice', question=question,
                                                      history='The station code is 999.', k=10), span('portuguese', '720'))
        assert before == p.q('snapshot')
        snapshot = args.output / 'snapshot.json'
        save(snapshot, before)
        p = session(snapshot)
        check('span restored', p.ask(question, speaker='alice'), span('portuguese', '720'))
        assert p.q('revise', id='portuguese', text='The station code is 812.')['ok']
        check('span updated', p.ask(question, speaker='alice'), span('portuguese', '812'))
        assert p.q('retract', id='portuguese')['ok']
        check('span retracted', p.ask(question, speaker='alice'), kind('unknown'))
    receipt = args.output / 'results.json'
    save(receipt, results)
    print(json.dumps(dict(checks=len(results), sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())), flush=True)


if __name__ == '__main__':
    main()
