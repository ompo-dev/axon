"""Diagnostic: compose relative-clause subgraphs by learned contractions.

SLOG gen has been consumed by the previous experiment. Learn atomic
subgraphs only from train, choose on dev, and report this as a follow-up.
The structural prior is a noun->modifier edge and a closed contiguous
subgraph with a single retained boundary node. Neither word patterns nor
semantic roles inside the contraction are hand-authored.
"""
import hashlib,importlib.util,json,statistics,time
from pathlib import Path
from collections import Counter,defaultdict
s=importlib.util.spec_from_file_location('slog',Path(__file__).with_name('audit-m1-slog-graphs.py'));b=importlib.util.module_from_spec(s);s.loader.exec_module(b);a=b.a;r=b.r;ROOT=b.ROOT

def acquire(lex,data):
    candidates=defaultdict(Counter)
    for words,meaning,g in data:
        shape=a.encode(words,lex);adj=defaultdict(set)
        for src,role,dst in g:
            if dst>=0:adj[src].add(dst)
        for anchor,rel,child in g:
            if rel!='nmod' or child<0 or shape[anchor]!='@N':continue
            nodes={anchor};todo=[child]
            while todo:
                node=todo.pop()
                if node in nodes:continue
                nodes.add(node);todo.extend(adj[node]-nodes)
            end=max(nodes)+1
            if min(nodes)!=anchor or end-anchor>12 or len(nodes)>5:continue
            if {i for i in range(anchor,end) if shape[i] in ('@N','@V','@P')}!=nodes:continue
            removed=nodes-{anchor}
            # Exactly one boundary node. Preserve every edge touching a
            # removed node and reject external connections.
            touch={(x,role,y) for x,role,y in g if x in removed or y in removed}
            if any(x not in nodes or (y>=0 and y not in nodes) for x,_,y in touch):continue
            pattern=shape[anchor:end]
            fragment=tuple(sorted((x-anchor,role,-1 if y<0 else y-anchor) for x,role,y in touch))
            if fragment:candidates[pattern][fragment]+=1
    return {p:next(iter(c)) for p,c in candidates.items() if len(c)==1 and sum(c.values())>=3}

def reduce(text,lex,pp,rc):
    words=text.split();shape=a.encode(words,lex);ids=list(range(len(words)));edges=set()
    while True:
        found=None
        for start in range(len(ids)-1,-1,-1):
            if shape[ids[start]]!='@N':continue
            for width in range(min(12,len(ids)-start),2,-1):
                p=tuple(shape[i] for i in ids[start:start+width]);f=rc.get(p)
                if f is None and p in pp:
                    role,unary=pp[p];f=((0,role,width-1),(width-1,unary,-1))
                if f is not None:found=(start,width,f);break
            if found is not None:break
        if found is None:break
        start,width,f=found
        for x,role,y in f:edges.add((ids[start+x],role,-1 if y<0 else ids[start+y]))
        del ids[start+1:start+width]
    return words,ids,edges

def predict(text,lex,bank,pp,rc,policy):
    old=r.predict(text,lex,bank,pp,'reduce')
    if policy=='fallback' and old is not None:return old
    words,ids,edges=reduce(text,lex,pp,rc)
    if not edges:return old
    p=a.predict(' '.join(words[i] for i in ids),lex,bank,'local',6,False)
    if p is None:return old
    out=frozenset(edges|{(ids[x],role,-1 if y<0 else ids[y]) for x,role,y in p})
    if any(i not in ids and not any(i==x or i==y for x,_,y in out) for i,w in enumerate(words) if w in lex):return old
    return out

def evaluate(rows,lex,bank,pp,rc,mode):
    by=defaultdict(Counter);times=[]
    for text,lf,family in rows:
        s=by[family];s['n']+=1
        t=time.perf_counter_ns();p=predict(text,lex,bank,pp,rc,mode);times.append((time.perf_counter_ns()-t)/1000)
        if p is not None:s['emitted']+=1
        try:words,l,g=b.graph(text,lf)
        except (ValueError,IndexError):s['unsupported_gold']+=1;continue
        if p==g and {i:lex[w] for i,w in enumerate(words) if w in lex}==l:s['correct']+=1
    return dict(n=len(rows),**{k:sum(v[k] for v in by.values()) for k in ('correct','emitted','unsupported_gold')},median_us=statistics.median(times),families=dict(by))

def main():
    out=ROOT/'subgraphs-v3.json';assert not out.exists();a.graph=b.graph
    lex,data=a.acquire(b.read('train'));a.LITERALS.update(w for words,l,g in data for i,w in enumerate(words) if i not in l);bank=a.fit(lex,data);pp=r.acquire(lex,data);rc=acquire(lex,data)
    print(json.dumps(dict(pp=len(pp),rc=len(rc),examples=list(rc.items())[:6])),flush=True)
    dev=[dict(mode=m,**evaluate(b.read('dev'),lex,bank,pp,rc,m)) for m in ('fallback','reduce')];chosen=max(dev,key=lambda x:(x['correct'],-x['emitted']))['mode'];print(json.dumps(dict(dev=dev,chosen=chosen)),flush=True)
    results=[]
    for split,file in [('test','test'),('gen','generalization_sets.zip')]:
        s=dict(split=split,mode=chosen,**evaluate(b.read(file),lex,bank,pp,rc,chosen));results.append(s);print(json.dumps(s),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(dev=dev,chosen=chosen,results=results,pp=len(pp),rc=len(rc)),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
