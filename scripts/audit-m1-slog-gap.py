"""Diagnostic gap binding via declarative graph reconstruction.

English do-support / question fronting is an explicit prior, not induced.
The graph parser, verb-role support and lexical forms are acquired from
training. Enumerate legal insertion sites without gold positions or labels.
SLOG gen has already been consumed; do not claim fresh generalization.
"""
import importlib.util,json,hashlib,statistics,time,sys
from pathlib import Path
from collections import Counter,defaultdict
s=importlib.util.spec_from_file_location('export',Path(__file__).with_name('export-m1-slog-subgraphs.py'));e=importlib.util.module_from_spec(s);s.loader.exec_module(e)
ROOT=e.ROOT

def acquire(lex,data):
    frames=defaultdict(Counter);types=defaultdict(Counter)
    for words,l,g in data:
        if words[-1]!='.':continue
        for i,(k,lemma) in l.items():
            if k!='V':continue
            roles=tuple(sorted(r for x,r,y in g if x==i and y>=0));frames[lemma][roles]+=1
            for x,r,y in g:
                if x==i and y>=0:types[lemma,r][l[y][0]]+=1
    return frames,types

def score(g,words,lex,frames,types):
    incoming=Counter(y for _,r,y in g if y>=0 and r!='nmod' and not r.startswith('nmod.'));nodes={i for i,w in enumerate(words) if w in lex};roots=nodes-{y for _,_,y in g if y>=0}
    if len(roots)!=1 or any(lex[words[i]][0]!='V' for i in roots):return None
    support=0;novel=0
    for i in nodes:
        k,lemma=lex[words[i]]
        if k=='V':
            rs=tuple(sorted(r for x,r,y in g if x==i and y>=0))
            if len(set(rs))!=len(rs) or not frames[lemma][rs]:return None
            support+=frames[lemma][rs].bit_length()
            for x,r,y in g:
                if x!=i or y<0:continue
                kind=lex[words[y]][0];c=types[lemma,r][kind];novel+=c==0
        elif k=='N' and sum(x==i and y<0 for x,r,y in g)!=1:return None
    return (-novel,support)

def propose(text,lex,bank,pp,rc,frames,types,nominal=False):
    w=text.split()
    if len(w)<5 or w[0] not in ('Who','What') or w[1]!='did' or w[-1]!='?':return None
    body=w[2:-1]
    if any(x not in lex and x not in e.a.LITERALS for x in body):return None
    first=next((i for i,x in enumerate(body) if lex.get(x,('',''))[0]=='V'),None)
    if first is None:return None
    candidates=[]
    for pos in range(first+1,len(body)+1):
        # A question about an object can occupy an ordinary noun phrase,
        # not only a proper-name slot. The determiner and lexical carrier
        # are synthetic; their unary predicate must never leak to output.
        carrier=next((x for x,(k,_) in sorted(lex.items()) if k=='N' and x.islower()),None) if nominal and w[0]=='What' else None
        insert=['a',carrier] if carrier else [w[0]];gap=pos+len(insert)-1
        surface=body[:pos]+insert+body[pos:]+['.'];mapping=list(range(2,2+pos))+([-1,0] if carrier else [0])+list(range(2+pos,len(w)-1))+[len(w)-1]
        if surface[0].capitalize() in e.a.LITERALS:surface[0]=surface[0].capitalize()
        g=e.v.predict(' '.join(surface),lex,bank,pp,rc,'reduce')
        if g is None or not any(y==gap for _,_,y in g):continue
        # Keep only candidates that bind the question exactly once as a role.
        if sum(y==gap for _,_,y in g)!=1 or any(x==gap and y>=0 for x,_,y in g):continue
        merit=score(g,surface,lex,frames,types)
        if merit is None:continue
        bound=frozenset((mapping[x],r,-1 if y<0 else mapping[y]) for x,r,y in g if not (carrier and x==gap and y<0))
        candidates.append((merit,pos,bound))
    if not candidates:return None
    return candidates

def predict(text,lex,bank,pp,rc,frames,types,policy):
    old=e.v.predict(text,lex,bank,pp,rc,'reduce')
    if policy=='baseline':return old
    if policy=='fallback' and old is not None:return old
    cs=propose(text,lex,bank,pp,rc,frames,types,nominal=policy=='nominal')
    if cs is None:return old
    if policy in ('unique','nominal'):
        gs={g for _,_,g in cs};return next(iter(gs)) if len(gs)==1 else old
    if policy=='rightmost':return max(cs,key=lambda c:c[1])[2]
    if policy=='ranked':return max(cs,key=lambda c:(c[0],c[1]))[2]
    return old

def evaluate(rows,lex,bank,pp,rc,frames,types,policy):
    by=defaultdict(Counter);times=[]
    for text,lf,family in rows:
        row=by[family];row['n']+=1
        t=time.perf_counter_ns();g=predict(text,lex,bank,pp,rc,frames,types,policy);times.append((time.perf_counter_ns()-t)/1000)
        if g is None:continue
        row['emitted']+=1;w,l,gold=e.b.graph(text,lf)
        if g==gold and {i:lex[x] for i,x in enumerate(w) if x in lex}==l:row['correct']+=1
    return dict(n=len(rows),correct=sum(x['correct'] for x in by.values()),emitted=sum(x['emitted'] for x in by.values()),median_us=statistics.median(times),families=dict(by))

def main():
    nominal='--nominal' in sys.argv
    out=ROOT/('gap-v4-nominal.json' if nominal else 'gap-v4.json');assert not out.exists();lex,bank,pp,rc=e.acquire();_,data=e.a.acquire(e.b.read('train'));frames,types=acquire(lex,data)
    print('verb frames',len(frames),sum(map(len,frames.values())),flush=True)
    dev=[x for x in e.b.read('dev') if x[0].split()[:2] in (['Who','did'],['What','did'])]
    policies=['baseline','nominal'] if nominal else ['baseline','unique','rightmost','ranked'];scores=[]
    for p in policies:
        # baseline cannot accidentally invoke gap reconstruction.
        s=dict(policy=p,**evaluate(dev,lex,bank,pp,rc,frames,types,p));scores.append(s);print(json.dumps(dict(event='dev',**s)),flush=True)
    # Prefer an explicit bounded gap policy only if it preserves dev score.
    chosen=max(scores[1:],key=lambda x:(x['correct'],-x['emitted']))['policy']
    if next(x for x in scores if x['policy']==chosen)['correct']<scores[0]['correct']:chosen='baseline'
    results=[]
    for split,file in [('test','test'),('gen','generalization_sets.zip')]:
        rows=e.b.read(file)
        for p in dict.fromkeys(['baseline',chosen]):
            s=dict(split=split,policy=p,**evaluate(rows,lex,bank,pp,rc,frames,types,p));results.append(s);print(json.dumps(dict(event='result',**s)),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(dev=scores,chosen=chosen,results=results),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
