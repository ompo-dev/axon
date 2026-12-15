"""Acquire typed modifier contractions from supervised graph edges.

The nmod edge family is the supplied structural prior. Surface patterns,
relations and definiteness are induced from train only. Reduce rightmost
matches, preserving original node identity, then parse the reduced graph.
COGS test/gen was consumed by the preceding experiment; dev selects the
route here, not test. This is not a new independent COGS result.
"""
import importlib.util,json,hashlib,time,statistics
from pathlib import Path
from collections import Counter,defaultdict
s=importlib.util.spec_from_file_location('graphs',Path(__file__).with_name('audit-m1-cogs-graphs.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT

def acquire(lex,data):
    candidates=defaultdict(Counter)
    for words,l,g in data:
        shape=a.encode(words,lex)
        for src,role,dst in g:
            if not role.startswith('nmod.') or not 2<=dst-src<=6 or shape[src]!='@N' or shape[dst]!='@N':continue
            p=shape[src:dst+1]
            if any(a.slots(p[1:-1])):continue
            unary=[r for x,r,y in g if x==dst and y==-1]
            if len(unary)==1:candidates[p][(role,unary[0])]+=1
    return {p:next(iter(c)) for p,c in candidates.items() if len(c)==1 and sum(c.values())>=3}

def reduce(text,lex,rules):
    words=text.split();shape=a.encode(words,lex);ids=list(range(len(words)));edges=set()
    for _ in range(128):
        found=False
        for start in range(len(ids)-1,-1,-1):
            for width in range(7,2,-1):
                end=start+width
                if end>len(ids):continue
                p=tuple(shape[i] for i in ids[start:end]);rule=rules.get(p)
                if rule is None:continue
                src,dst=ids[start],ids[end-1];edges.add((src,rule[0],dst));edges.add((dst,rule[1],-1));del ids[start+1:end];found=True;break
            if found:break
        if not found:break
    return words,ids,edges

def predict(text,lex,bank,rules,mode):
    old=a.predict(text,lex,bank,'local',6,False)
    if mode=='fallback' and old is not None:return old
    words,ids,edges=reduce(text,lex,rules)
    if not edges:return old
    core=' '.join(words[i] for i in ids);p=a.predict(core,lex,bank,'local',6,False)
    if p is None:return old
    out=frozenset(edges|{(ids[x],r,-1 if y<0 else ids[y]) for x,r,y in p})
    # No accidental loss of semantic anchors in a rewrite.
    if any(i not in ids and not any(i==x or i==y for x,_,y in out) for i,w in enumerate(words) if w in lex):return old
    return out

def evaluate(rows,lex,bank,rules,mode):
    by=defaultdict(Counter);times=[]
    for text,lf,family in rows:
        row=by[family];row['n']+=1;_,goldlex,gold=a.graph(text,lf)
        t=time.perf_counter_ns();p=predict(text,lex,bank,rules,mode);times.append((time.perf_counter_ns()-t)/1000)
        if p is None:continue
        row['emitted']+=1
        actual={i:lex[w] for i,w in enumerate(text.split()) if w in lex}
        if p==gold and actual==goldlex:row['correct']+=1
    return dict(n=len(rows),correct=sum(x['correct'] for x in by.values()),emitted=sum(x['emitted'] for x in by.values()),median_us=statistics.median(times),families=dict(by))

def main():
    out=ROOT/'reduction-v2.json';assert not out.exists();lex,data=a.acquire(a.load('train'));a.LITERALS.update(w for words,l,g in data for i,w in enumerate(words) if i not in l);bank=a.fit(lex,data);rules=acquire(lex,data)
    print(json.dumps(dict(rules=[[p,v] for p,v in sorted(rules.items())])),flush=True)
    dev=[dict(mode=m,**evaluate(a.load('dev'),lex,bank,rules,m)) for m in ['fallback','reduce']];mode=max(dev,key=lambda x:(x['correct'],-x['emitted']))['mode'];print(json.dumps(dict(dev=dev,chosen=mode)),flush=True)
    results=[]
    for split in ('test','gen'):
        result=dict(split=split,mode=mode,**evaluate(a.load(split),lex,bank,rules,mode));results.append(result);print(json.dumps(result),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(rules=[[p,v] for p,v in sorted(rules.items())],dev=dev,chosen=mode,results=results),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
