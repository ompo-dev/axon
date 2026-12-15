"""Learn short relational joins from supervised QA examples, not teacher output.

Hypothesis class: sentence templates inferred from column variability, query
slots, inverse binary relations, shared-class joins and bijective lexical
alignment. A bounded grammar bias is supplied; arbitrary programs are not.
"""
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import statistics
import time
import sys
from collections import defaultdict,Counter

spec=importlib.util.spec_from_file_location('g',Path(__file__).with_name('audit-m1-event-grammar.py'));g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
OUT=g.ROOT/('inductive-joins-v2' if '--v2' in sys.argv else 'inductive-joins')
FILES={
 'deduction':('task_15-basic_deduction',[(12553,'bf998612acb6b0072cb65edc38868fc36650b2154c391532f05f0763416b17ba'),(4505,'669942b248bbaeefd9df44367619b91864be57407810051b34aad48bd58b1f0f'),(13667,'21f6c5c5372212f7768dadd8d4d742dad066dd0e1e8bb9266fcf28f6dcd9faf7')]),
 'induction':('task_16-basic_induction',[(38713,'a7ddd0b13ec4ce15a1bbd2b020c7dae4911f721484669f0c36e0f55d6e1fc83e'),(7169,'69e9bbd0a1846343cd6104343718385b2b7d93814b767153e3955f48475280ad'),(42544,'12512d207fb2356419b6a2bed37c6b4b1da8fb1d91118d4eb4028dc8fe264a10')]),
 'binary':('task_4-two_argument_relations',[(17608,'6833cee2ffed74f8aa6fa31cb9862df8945fa302d7d1bde13964e67c4213e4b2'),(5163,'07560da421326dea999052a749ea3630df1e0deabc4d82c553bfbadfae0e6a4b'),(18863,'e92fc23cab823b5257a0422273a9456785e22ab7272d56aa5301201b21c0a0e2')])
}
for k,(folder,specs) in FILES.items():
    for split,(size,sha) in zip(('train','validation','test'),specs):g.FILES[k+'-'+split]=(folder,split,size,sha)
def tokens(s):return g.words(s.casefold())
def templates(strings):
    groups=defaultdict(set)
    for s in strings:
        w=tuple(tokens(s));groups[len(w)].add(w)
    out=[]
    for _,rows in sorted(groups.items()):
        cols=list(zip(*sorted(rows)));out.append([c[0] if len(set(c))==1 else '@' for c in cols])
    return out
def match(p,s):
    w=tokens(s)
    if len(p)!=len(w) or any(a!='@' and a!=b for a,b in zip(p,w)):return None
    return tuple(b for a,b in zip(p,w) if a=='@')
def facts(r,m):
    out=[[] for p in m['facts']]
    for s in r['passage'].splitlines():
        for i,p in enumerate(m['facts']):
            v=match(p,s)
            if v is not None:out[i].append(v)
    return out
def interpret(m,r):
    fs=facts(r,m);q=[(i,v) for i,p in enumerate(m['questions']) if (v:=match(p,r['question'])) is not None]
    if len(q)!=1:return []
    qi,vs=q[0];rule=m['rules'][qi];out=[]
    if rule[0]=='binary':
        _,sub,rel,reverse=rule
        # Orientation is represented by swapping the fact tuple first.
        for x,d,y in fs[0]:
            if reverse:d=m['inverse'].get(d)
            if d==vs[rel] and y==vs[sub]:out.append(x)
            if m['inverse'].get(d)==vs[rel] and x==vs[sub]:out.append(y)
    elif rule[0]=='class':
        _,membership,properties=rule
        classes={c for e,c in fs[membership] if e==vs[0]}
        for e,c in fs[properties]:
            if m['align'].get(e,e) in classes:out.append(m['align'].get(c,c))
    elif rule[0]=='shared':
        _,membership,properties=rule
        classes={c for e,c in fs[membership] if e==vs[0]}
        peers={e for e,c in fs[membership] if c in classes}
        out=[v for e,v in fs[properties] if e in peers]
    return sorted(set(out))
def score(m,rows):return sum(interpret(m,r)==[r['answer'].casefold()] for r in rows)
def learn(k,rows):
    m=dict(facts=templates(s for r in rows for s in r['passage'].splitlines()),questions=templates(r['question'] for r in rows),rules=[],align={},inverse={})
    candidates=[]
    if k=='binary':
        domains=sorted({v[1] for r in rows for v in facts(r,m)[0]})
        assert len(domains)<=6
        if '--v2' in sys.argv:
            # Discover variable positions using the observed fact domains;
            # distinguish question frames with the same length but different
            # arrangement of literals. No question wording is hard-coded.
            lex={v for r in rows for tup in facts(r,m)[0] for v in tup}
            m['questions']=[list(p) for p in sorted({tuple('@' if v in lex else v for v in tokens(r['question'])) for r in rows})]
        for perm in itertools.permutations(domains):
            inv=dict(zip(domains,perm))
            if any(inv[inv[v]]!=v or inv[v]==v for v in domains):continue
            for roles in itertools.product([(0,1,False),(1,0,False),(0,1,True),(1,0,True)],repeat=len(m['questions'])):
                candidates.append({**m,'inverse':inv,'rules':[['binary',*x] for x in roles]})
    elif k=='deduction':
        assert len(m['facts'])==2
        for membership,properties in [(0,1),(1,0)]:
            src=sorted({v for r in rows for p in facts(r,m)[properties] for v in p})
            dst=sorted({v[1] for r in rows for v in facts(r,m)[membership]})
            if len(src)!=len(dst) or len(src)>6:continue
            for perm in itertools.permutations(dst):candidates.append({**m,'align':dict(zip(src,perm)),'rules':[['class',membership,properties]]})
    else:
        candidates=[{**m,'rules':[['shared',i,1-i]]} for i in (0,1)]
    assert candidates,(k,m)
    best=max(candidates,key=lambda c:score(c,rows))
    return best,len(candidates)
def main():
    OUT.mkdir(exist_ok=False);records=[]
    for k in FILES:
        fit=g.load(k+'-train');val=g.load(k+'-validation');t=time.perf_counter();m,n=learn(k,fit)
        b=json.dumps(m,separators=(',',':')).encode();(OUT/(k+'.json')).write_bytes(b)
        g.emit(event='fit',kind=k,candidates=n,train=score(m,fit),n=len(fit),validation=score(m,val),validation_n=len(val),bytes=len(b),seconds=time.perf_counter()-t,sha256=hashlib.sha256(b).hexdigest())
        test=g.load(k+'-test');seen={(r['passage'],r['question']) for r in fit+val};test=[r for r in test if (r['passage'],r['question']) not in seen]
        times=[];correct=covered=0
        for r in test:
            t=time.perf_counter();v=interpret(m,r);times.append((time.perf_counter()-t)*1000);correct+=v==[r['answer'].casefold()];covered+=r['answer'].casefold() in v
            records.append(dict(kind=k,question=r['question'],expected=r['answer'],candidates=v))
        g.emit(event='test',kind=k,n=len(test),exact=correct,gold_covered=covered,median_ms=statistics.median(times))
    (OUT/'records.json').write_text(json.dumps(records,separators=(',',':')))
if __name__=='__main__':main()
