"""Reverse semantic graphs into surface sentences using acquired patterns.

Canonical node order follows graph edges, never original word positions.
Input to the generator is only node kind/lemma, role edges and definiteness.
Exact reference text is a lower bound (multiple realizations can be valid).
Roundtrip is measured with the existing imperfect parser, not a certificate.
COGS is already consumed; this is a generation diagnostic, not a new reserve.
"""
import importlib.util,json,hashlib,time,statistics,random
from pathlib import Path
from collections import Counter,defaultdict
s=importlib.util.spec_from_file_location('graphs',Path(__file__).with_name('audit-m1-cogs-graphs.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT

def canonical(lex,edges):
    if not lex:return None
    incoming={d for _,_,d in edges if d>=0};roots=set(lex)-incoming
    if len(roots)!=1:return None
    adj=defaultdict(list)
    for src,role,dst in edges:adj[src].append((role,dst))
    ids={};order=[]
    def visit(node):
        if node in ids:return
        ids[node]=len(order);order.append(node)
        # Distinct outgoing role labels permit canonical traversal without
        # source IDs. Refuse ties instead of relying on original positions.
        children=[(r,d) for r,d in adj[node] if d>=0]
        if len({r for r,d in children})!=len(children):raise ValueError('ambiguous role')
        for _,d in sorted(children):visit(d)
    try:visit(next(iter(roots)))
    except (ValueError,RecursionError):return None
    if len(order)!=len(lex):return None
    shape=(tuple(lex[i][0] for i in order),tuple(sorted((ids[src],r,-1 if dst<0 else ids[dst]) for src,r,dst in edges)))
    return shape,tuple(lex[i][1] for i in order),ids

def choose(c):
    if not c:return None
    return c.most_common(1)[0][0]

def acquire(data):
    templates=defaultdict(Counter);morph=defaultdict(Counter);fallback=defaultdict(Counter);used=0
    for words,l,g in data:
        c=canonical(l,g)
        if c is None:continue
        shape,lemmas,ids=c;pattern=tuple(ids[i] if i in ids else w for i,w in enumerate(words));templates[shape][pattern]+=1;used+=1
        for i,(kind,lemma) in l.items():
            prev=pattern[i-1] if i else '<start>'
            # Collapse lexical slot to its category, retain literal context.
            prev=shape[0][prev] if isinstance(prev,int) else prev
            morph[(kind,lemma,prev)][words[i]]+=1;fallback[(kind,lemma)][words[i]]+=1
    return templates,morph,fallback,used

def realize(meaning,bank):
    shape,lemmas=meaning;templates,morph,fallback,_=bank
    pattern=choose(templates.get(shape))
    if pattern is None:return None
    out=[]
    for i,slot in enumerate(pattern):
        if isinstance(slot,str):out.append(slot);continue
        kind,lemma=shape[0][slot],lemmas[slot]
        prev=pattern[i-1] if i else '<start>';prev=shape[0][prev] if isinstance(prev,int) else prev
        w=choose(morph.get((kind,lemma,prev))) or choose(fallback.get((kind,lemma)))
        if w is None:return None
        out.append(w)
    return ' '.join(out)

def evaluate(rows,bank,lex,parser):
    exact=emitted=roundtrip=unsupported=0;families=defaultdict(Counter);times=[]
    for text,lf,family in rows:
        f=families[family];f['n']+=1;_,l,g=a.graph(text,lf);c=canonical(l,g)
        if c is None:unsupported+=1;continue
        shape,lemmas,ids=c
        # Prove independence from source position by renaming all node IDs.
        ids=list(l);shuffled=ids.copy();random.Random(83174).shuffle(shuffled);rename=dict(zip(ids,shuffled))
        changed=canonical({rename[i]:v for i,v in l.items()},frozenset((rename[x],r,-1 if y<0 else rename[y]) for x,r,y in g))
        assert changed is not None and changed[:2]==(shape,lemmas)
        t=time.perf_counter_ns();pred=realize((shape,lemmas),bank);times.append((time.perf_counter_ns()-t)/1000)
        if pred is None:continue
        emitted+=1;f['emitted']+=1
        if pred==text:exact+=1;f['exact']+=1
        pg=a.predict(pred,lex,parser,'local',6,False)
        if pg is not None:
            pl={i:lex[w] for i,w in enumerate(pred.split()) if w in lex};pc=canonical(pl,pg)
            if pc is not None and pc[:2]==(shape,lemmas):roundtrip+=1;f['roundtrip']+=1
    return dict(n=len(rows),emitted=emitted,exact=exact,roundtrip=roundtrip,unsupported=unsupported,median_us=statistics.median(times),families=dict(families))

def main():
    out=ROOT/'realization.json';assert not out.exists();lex,data=a.acquire(a.load('train'));a.LITERALS.update(w for words,l,g in data for i,w in enumerate(words) if i not in l);parser=a.fit(lex,data);bank=acquire(data)
    print(json.dumps(dict(event='fit',examples=bank[3],templates=len(bank[0]),morph=len(bank[1]),fallback=len(bank[2]))),flush=True)
    results=[]
    for split in ('dev','test','gen'):
        row=dict(split=split,**evaluate(a.load(split),bank,lex,parser));results.append(row);print(json.dumps(row),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(results,f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
