"""Exercise deferred native clarification against mutable, scoped observations."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('checks require assertions')
    args.output.mkdir()
    module = runpy.run_path(str(Path(__file__).with_name('audit-m1-integrated-session.py')))
    graph = Path('.axon-memory/m1-slog-v1/graphs-v4.axcg.json').resolve()
    graph_hash = hashlib.sha256(graph.read_bytes()).hexdigest()
    assert graph_hash == '8279368694236b35c609e3ebcc175a2a36212578455759827eb42abc504aab37'
    frame = args.output / 'frames.json'
    with frame.open('x',encoding='utf-8') as f:
        json.dump([[['@','is','based','in','[mask]'],'base',4]],f)
    counts = Counter()
    with (args.output/'raw.jsonl').open('x',encoding='utf-8') as stream:
        def check(name, got, expected):
            counts[name] += 1
            stream.write(json.dumps(dict(case=name,got=got,expected=expected))+'\n')
            assert got == expected, (name,got,expected)

        for mode in (0,1):
            for key in list(os.environ):
                if key.startswith('AXON_'):
                    del os.environ[key]
            os.environ.update(AXON_EVIDENCE_ARBITRATION='1', AXON_INDEXED_FRAMES='1',
                              AXON_PARALLEL_HYPOTHESES=str(mode),
                              AXON_FRAME_PATH=str(frame.resolve()), AXON_GRAPH_PATH=str(graph))
            process=module['Process'](scope=9999)
            denied={'error':'selection rejected'}
            try:
                for i in range(64):
                    assert process.q('reset')['ok']
                    process.observe('first',f'Agency is based in point{i}alpha.',speaker='Alice')
                    process.observe('second',f'Agency is based in point{i}beta.',speaker='Bob')
                    process.observe('gfirst','Evelyn liked the clock.',speaker='Alice')
                    process.observe('gsecond','Evelyn liked the cake.',speaker='Bob')

                    def review(question,scope=1,speaker=''):
                        v=process.q('review',scope=scope,speaker=speaker,question=question,k=1)
                        assert v['response']['kind']=='clarification',v
                        return v

                    def select(receipt,choice=0,scope=1,speaker=''):
                        return process.q('select',scope=scope,speaker=speaker,ticket=receipt['ticket'],choice=choice)

                    q='Agency is based in [mask]'
                    old=review(q)
                    check('incomplete input rejects ticket',process.q('review',scope=1,speaker='',
                          question=q,k=0)['ticket'],None)
                    check('expired after replacement query',select(old),denied)
                    saved=review(q)
                    choices={r['value']:r['observations'] for r in saved['response']['choices']}
                    check('record both witnesses',choices,{f'point{i}alpha':['first'],f'point{i}beta':['second']})
                    check('foreign author rejects ticket',select(saved,speaker='Bob'),denied)
                    check('foreign scope rejects ticket',select(saved,scope=2),denied)
                    check('unknown option rejects ticket',select(saved,choice=5),denied)
                    before=process.q('snapshot')
                    check('valid selection returns evidence',select(saved,choice=1),
                          {'selected':saved['response']['choices'][1]})
                    check('selection preserves observations',process.q('snapshot'),before)
                    check('replayed selection is refused',select(saved),denied)

                    ref=review(q)
                    assert process.q('revise',id='second',text='Agency is based in another.')['ok']
                    check('editing a witness expires the ticket',select(ref),denied)
                    ref=review(q)
                    assert process.q('retract',id='second')['ok']
                    check('retracting a witness expires the ticket',select(ref),denied)
                    process.observe('third','Agency is based in other.',speaker='Bob')
                    ref=review(q)
                    graph_ref=review('What did Evelyn like?')
                    check('reviewing another question expires the old ticket',select(ref),denied)
                    check('select graph evidence',select(graph_ref),
                          {'selected':graph_ref['response']['choices'][0]})
                    broad=review(q,scope=0)
                    process.observe('foreign','Agency is based in far.',session=2)
                    check('global ticket expires if any scope changes',select(broad,scope=0),denied)
                    scoped=review(q)
                    assert process.q('revise',id='foreign',text='Agency is based in farther.')['ok']
                    check('independent scope edit preserves scoped ticket',select(scoped),
                          {'selected':scoped['response']['choices'][0]})
                    scoped=review(q)
                    assert process.q('reset')['ok']
                    check('reset discards ticket',select(scoped),denied)
            finally:
                process.close()
    report=dict(total=sum(counts.values()),checks=dict(counts),graph=graph_hash,
                executable=hashlib.sha256(module['EXE'].read_bytes()).hexdigest(),
                evidence=hashlib.sha256((args.output/'raw.jsonl').read_bytes()).hexdigest())
    with (args.output/'report.json').open('x',encoding='utf-8') as f:
        json.dump(report,f)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
