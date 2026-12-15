"""Development-only selection of evidence retrieval from raw observations.

The seven previous evaluation conversations are a consumed diagnostic set,
not a fresh reserve. No answers, gold or query style enter the scorer.
"""
import importlib.util
import json
from collections import Counter
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('natural', Path(__file__).with_name('audit-m1-natural-dialogue.py'))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def scores(turns, qs, membership):
    d = [Counter(a.words(t['speaker']+' '+t['text'])) for t in turns]
    q = [Counter(a.words(t['speaker']+' '+t['text'])) for t in qs]
    content = [Counter(a.words(t['text'])) for t in turns]
    question = [Counter(a.words(t['text'])) for t in qs]
    windows = [sum((d[j] for j in range(max(0,i-1),min(len(d),i+2)) if turns[j]['session']==t['session']),Counter()) for i,t in enumerate(turns)]
    sessions = {}
    for t,row in zip(turns,d):
        sessions.setdefault(t['session'],Counter()).update(row)
    session_ids = list(sessions)
    indices = [session_ids.index(t['session']) for t in turns]
    def hybrid(rows, queries):
        return .55*a.scale(a.bm25(rows,queries))+.25*a.scale(a.bm25([a.chargrams(x) for x in rows],[a.chargrams(x) for x in queries]))+.2*a.scale(a.semantic(rows,queries,membership))
    base = .7*hybrid(d,q)+.3*(.75*a.scale(a.bm25(windows,q))+.25*a.scale(a.bm25(list(sessions.values()),q))[:,indices])
    pure = hybrid(content,question)
    semantic_window = a.scale(a.semantic(windows,question,membership))
    # Two-hop lexical association using observed content only. Weight rare
    # terms and normalize each message, then propagate initial relevance.
    vocab = {k:i for i,k in enumerate(sorted({k for row in content for k in row}))}
    dx = a.rows_csr(content,vocab)
    df = np.asarray((dx>0).sum(0)).ravel()
    dx.data[:] = 1
    dx = dx.multiply(np.log1p((len(d)-df+.5)/(df+.5))**.5).tocsr()
    norms = np.sqrt(np.maximum(np.asarray(dx.multiply(dx).sum(1)).ravel(),1e-8))
    dx = dx.multiply(1/norms[:,None]).tocsr()
    graph = (dx@dx.T).toarray()
    np.fill_diagonal(graph,0)
    # Keep at most eight links per turn to reduce topic drift.
    top = np.argsort(-graph,axis=1,kind='stable')[:,:8]
    sparse = np.zeros_like(graph)
    np.put_along_axis(sparse,top,np.take_along_axis(graph,top,axis=1),axis=1)
    sparse /= np.maximum(sparse.sum(1,keepdims=True),1e-8)
    association = a.scale(pure@sparse)
    return {'baseline':base,'content15':.85*base+.15*pure,'content35':.65*base+.35*pure,'semantic-window15':.85*base+.15*semantic_window,'semantic-window35':.65*base+.35*semantic_window,'association10':.9*base+.1*association,'association25':.75*base+.25*association,'combined':.7*base+.15*pure+.15*association}


def main():
    out = a.ROOT/'implicit-memory-v1.json'
    assert not out.exists()
    names, mem = a.t.restore()
    membership = dict(zip(names,mem))
    data = a.load('conv.json')
    aggregate = {}
    for conv in data:
        sid = conv['sample_id']
        turns = a.prepare(conv['conversation'])
        ids = {r['id'] for r in turns}
        qs = []
        for j,r in enumerate(conv['qa']):
            gold = a.evidence(r,ids)
            if gold is None: continue
            for style,(field,speaker) in a.STYLES.items():
                if not isinstance(r.get(field),str) or not r[field].strip(): continue
                qs.append(dict(index=j,style=style,text=r[field],speaker=r.get(speaker) or '',gold=gold))
        split = 'dev' if sid in a.DEV else 'consumed'
        for method,s in scores(turns,qs,membership).items():
            ranks = a.rank(s)
            for style in a.STYLES:
                ix = [i for i,r in enumerate(qs) if r['style']==style]
                key = (split,method,style)
                a.add(aggregate.setdefault(key,{}),a.metrics(ranks[ix],[qs[i] for i in ix],turns))
        a.emit(event='conversation',id=sid,split=split,queries=len(qs))
    methods = sorted({m for _,m,_ in aggregate})
    selection = {m:sum(aggregate['dev',m,s]['recall5_sum']+aggregate['dev',m,s]['all5'] for s in a.STYLES) for m in methods}
    chosen = max(methods,key=selection.get)
    records = [dict(split=sp,method=m,style=s,**v) for (sp,m,s),v in aggregate.items()]
    with out.open('x',encoding='utf8') as f: json.dump(dict(selection=selection,chosen=chosen,records=records),f,indent=2)
    for m in methods:
        for sp in ('dev','consumed'):
            rows = [aggregate[sp,m,s] for s in a.STYLES]
            a.emit(method=m,split=sp,all5=sum(r['all5'] for r in rows),implicit=aggregate[sp,m,'implicit']['all5'],n=sum(r['n'] for r in rows),objective=sum(r['all5']+r['recall5_sum'] for r in rows))
    a.emit(chosen=chosen)


if __name__ == '__main__':
    main()
