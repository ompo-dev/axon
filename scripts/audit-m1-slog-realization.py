"""Diagnostic inverse of the acquired contractions: graphs -> utterances.

Use only semantic node identities, kinds, lemmas and directed role edges.
No source positions, reference tokens or evaluation labels at realization.
All patterns/morphology come from train. SLOG gen is already consumed;
roundtrip through the imperfect parser is consistency, not independent truth.
"""
import importlib.util,json,hashlib,statistics,time,random
from pathlib import Path
from collections import Counter,defaultdict
def load(name,path):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(path));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
e=load('export','export-m1-slog-subgraphs.py');z=load('realization','audit-m1-cogs-realization.py');ROOT=e.ROOT

def rooted(root,kinds,edges):
    adj=defaultdict(list)
    for x,r,y in edges:
        if y>=0:adj[x].append((r,y))
    order=[];ids={}
    def visit(x):
        if x in ids:return
        ids[x]=len(order);order.append(x)
        if len({r for r,_ in adj[x]})!=len(adj[x]):raise ValueError('ambiguous children')
        for _,y in sorted(adj[x]):visit(y)
    try:visit(root)
    except (ValueError,RecursionError):return None
    if set(order)!=set(kinds):return None
    sig=(tuple(kinds[i] for i in order),tuple(sorted((ids[x],r,-1 if y<0 else ids[y]) for x,r,y in edges)))
    return sig,order,ids

def inverse(pp,rc):
    candidates=defaultdict(set)
    allrules={**{p:((0,x[0],len(p)-1),(len(p)-1,x[1],-1)) for p,x in pp.items()},**rc}
    for p,f in allrules.items():
        kinds={i:w[1:] for i,w in enumerate(p) if w in ('@N','@P','@V')};c=rooted(0,kinds,f)
        if c is None:continue
        sig,order,ids=c;pattern=tuple(ids[i] if i in ids else w for i,w in enumerate(p));candidates[sig].add(pattern)
    # Deterministic shortest surface realization; synonyms of structure
    # are not chosen by a test reference. repr gives a stable tie break.
    return {k:min(v,key=lambda p:(len(p),repr(p))) for k,v in candidates.items()}

def realize(lex,edges,bank,reverse):
    canonical=z.canonical(lex,edges)
    if canonical is None:return None
    rank=canonical[2];alllex=lex;lex=lex.copy();edges=set(edges);expansion={}
    while True:
        adj=defaultdict(set)
        for x,r,y in edges:
            if y>=0:adj[x].add(y)
        found=[]
        for x,r,y in edges:
            if y<0 or not (r=='nmod' or r.startswith('nmod.')) or x in expansion:continue
            nodes={x};todo=[y]
            while todo:
                node=todo.pop()
                if node in nodes:continue
                nodes.add(node);todo.extend(adj[node]-nodes)
            removed=nodes-{x};touch={(u,k,v) for u,k,v in edges if u in removed or v in removed}
            if any(u not in nodes or (v>=0 and v not in nodes) for u,k,v in touch):continue
            c=rooted(x,{i:lex[i][0] for i in nodes},touch)
            if c is None or c[0] not in reverse:continue
            pattern=reverse[c[0]];found.append((len(nodes),rank[x],x,removed,touch,pattern,c[1]))
        if not found:break
        _,_,x,removed,touch,pattern,order=min(found,key=lambda v:(v[0],v[1]))
        expansion[x]=tuple(order[i] if isinstance(i,int) else i for i in pattern)
        edges.difference_update(touch)
        for i in removed:del lex[i]
    c=z.canonical(lex,edges)
    if c is None:return None
    shape,lemmas,ids=c;order=sorted(ids,key=ids.get);templates,morph,fallback,_=bank
    pattern=z.choose(templates.get(shape))
    if pattern is None:return None
    core=tuple(order[i] if isinstance(i,int) else i for i in pattern)
    def emit(pattern,skip=0):
        out=[]
        for i,v in enumerate(pattern):
            if i<skip:continue
            if isinstance(v,str):out.append(v);continue
            kind,lemma=alllex[v];prev=pattern[i-1] if i else '<start>';prev=alllex[prev][0] if isinstance(prev,int) else prev
            w=z.choose(morph.get((kind,lemma,prev))) or z.choose(fallback.get((kind,lemma)))
            if w is None:raise ValueError('unknown morphology')
            out.append(w)
            if v in expansion:out.extend(emit(expansion[v],1))
        return out
    try:return ' '.join(emit(core))
    except (ValueError,RecursionError):return None

def evaluate(rows,lex,parser,pp,rc,bank,reverse):
    by=defaultdict(Counter);times=[]
    for text,lf,family in rows:
        row=by[family];row['n']+=1;_,l,g=e.b.graph(text,lf);c=z.canonical(l,g)
        if c is None:row['unsupported']+=1;continue
        t=time.perf_counter_ns();p=realize(l,g,bank,reverse);times.append((time.perf_counter_ns()-t)/1000)
        # Re-index all graph nodes; output must not change with token IDs.
        ids=list(l);perm=ids.copy();random.Random(74181).shuffle(perm);rename=dict(zip(ids,perm));assert p==realize({rename[i]:v for i,v in l.items()},frozenset((rename[x],r,-1 if y<0 else rename[y]) for x,r,y in g),bank,reverse)
        if p is None:continue
        row['emitted']+=1;row['exact']+=p==text
        pred=e.v.predict(p,lex,parser,pp,rc,'reduce')
        if pred is not None:
            pl={i:lex[w] for i,w in enumerate(p.split()) if w in lex};pc=z.canonical(pl,pred)
            if pc is not None and pc[:2]==c[:2]:row['roundtrip']+=1
    return dict(n=len(rows),**{k:sum(v[k] for v in by.values()) for k in ('emitted','exact','roundtrip','unsupported')},median_us=statistics.median(times),families=dict(by))

def main():
    out=ROOT/'realization-v3.json';assert not out.exists();lex,parser,pp,rc=e.acquire();_,data=e.a.acquire(e.b.read('train'));bank=z.acquire(data);reverse=inverse(pp,rc);print('inverse patterns',len(reverse),flush=True)
    rows=[]
    for split,file in [('test','test'),('gen','generalization_sets.zip')]:
        data=e.b.read(file)
        for mode,inv in [('whole',{}),('compose',reverse)]:
            result=dict(split=split,mode=mode,**evaluate(data,lex,parser,pp,rc,bank,inv));rows.append(result);print(json.dumps(result),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(patterns=len(reverse),results=rows),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
