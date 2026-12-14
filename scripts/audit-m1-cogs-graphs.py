"""Induce semantic graph fragments from paired text and logical forms.

COGS train supplies semantic supervision; dev chooses local context radius.
No grammar, parser, gold tags or logical forms at inference. Compare whole
abstract sentence templates with factorized per-anchor graph fragments.
Graph-set equality is measured, not the official string exact-match metric.
"""
from collections import Counter,defaultdict
import hashlib,json,re,statistics,time
from pathlib import Path
ROOT=Path('.axon-memory/m1-cogs-v1')
SHA={'train':'220b3804b562c0156ee986eff1bdd15c27e52142549362a64f57baf86e304c78','dev':'ab66388a309c7ac1ad210c781a6a0ce12281a9ef24619a12422a752cef61bc21','test':'68f8e51e9f6d9cd22d64efe68dd21d7ea5ba327e9a2359481030161aea757035','gen':'d013d9eee0bafc153f8decc85f42814ac97260f84964d980e1e2b84577b82361'}
ATOM=re.compile(r'^(\* )?(.+?) \( (.+?) \)$')
VAR=re.compile(r'^x _ (\d+)$')

def load(split):
    b=(ROOT/(split+'.tsv')).read_bytes();assert hashlib.sha256(b).hexdigest()==SHA[split]
    return [line.split('\t') for line in b.decode().splitlines()]

def graph(text,lf):
    words=text.split();out=set();lex={}
    def arg(s):
        m=VAR.fullmatch(s)
        if m:return int(m[1])
        ids=[i for i,w in enumerate(words) if w==s]
        if len(ids)!=1:raise ValueError('ambiguous constant')
        lex[ids[0]]=('P',s);return ids[0]
    for a in re.split(r' ; | AND ',lf):
        m=ATOM.fullmatch(a)
        if not m:raise ValueError('atom')
        definite,pred,args=m.groups();parts=pred.split(' . ');args=tuple(arg(x) for x in args.split(' , '))
        source=args[0];kind='N' if len(args)==1 or parts[1]=='nmod' else 'V';lemma=parts[0]
        if source in lex and lex[source]!=(kind,lemma):raise ValueError('lexical ambiguity')
        lex[source]=(kind,lemma)
        out.add((source,('def' if definite else 'noun') if len(args)==1 else '.'.join(parts[1:]),args[1] if len(args)>1 else -1))
    return words,lex,frozenset(out)

def unique(d):return {k:next(iter(v)) for k,v in d.items() if len(v)==1}

def acquire(rows):
    senses=defaultdict(set);data=[];bad=0
    for text,lf,kind in rows:
        if kind=='primitive':
            if text==lf:senses[text].add(('P',text))
            elif ' . agent (' in lf or ' . theme (' in lf:senses[text].add(('V',text))
            elif ' ( a )' in lf:senses[text].add(('N',text))
            continue
        try:w,l,g=graph(text,lf)
        except (ValueError,IndexError):bad+=1;continue
        for i,v in l.items():senses[w[i]].add(v)
        data.append((w,l,g))
    lex=unique(senses);print(json.dumps(dict(event='lexicon',size=len(lex),ambiguous=len(senses)-len(lex),skipped=bad,examples=len(data))),flush=True)
    return lex,data

def encode(words,lex):
    return tuple('@'+lex[w][0] if w in lex else w for w in words)

def slots(shape):return [i for i,w in enumerate(shape) if w in ('@N','@V','@P')]

def context(shape,idx,r):
    # Literal boundaries and semantic slots, including relative gaps.
    return tuple(shape[max(0,idx-r):idx]),shape[idx],tuple(shape[idx+1:idx+r+1]),idx<r,len(shape)-idx-1<r

def fit(lex,data):
    global_counts=defaultdict(Counter);local=[defaultdict(Counter) for _ in range(7)];used=0
    for words,meaning,g in data:
        shape=encode(words,lex);ids=slots(shape);idx={v:i for i,v in enumerate(ids)}
        if set(meaning)!=set(ids) or any(lex[words[i]]!=v for i,v in meaning.items()):continue
        global_counts[shape][tuple(sorted(g))]+=1;used+=1
        for i in ids:
            if shape[i]=='@P':continue
            fragment=tuple(sorted((role,-999 if dst<0 else idx[dst]-idx[i]) for src,role,dst in g if src==i))
            for r in range(1,7):local[r][context(shape,i,r)][fragment]+=1
    print(json.dumps(dict(event='fit',used=used,global_patterns=len(global_counts),local_patterns=[len(c) for c in local])),flush=True)
    return global_counts,local

def choose(c,strict):
    if not c:return None
    best,n=c.most_common(1)[0]
    if strict and (len(c)!=1 or n<2):return None
    if len(c)>1 and c.most_common(2)[1][1]==n:return None
    return best

def predict(text,lex,bank,mode,radius,strict):
    words=text.split();shape=encode(words,lex);ids=slots(shape);global_counts,local=bank
    if not ids or any(w not in lex and w.isalpha() and w not in LITERALS for w in words):return None
    if mode=='whole':
        g=choose(global_counts.get(shape),strict);return frozenset(g) if g is not None else None
    out=set()
    for at,i in enumerate(ids):
        if shape[i]=='@P':continue
        fragment=None
        for r in range(radius,0,-1):
            fragment=choose(local[r].get(context(shape,i,r)),strict)
            if fragment is not None:break
        if fragment is None:return None
        for role,offset in fragment:
            if offset==-999:dst=-1
            elif 0<=at+offset<len(ids):dst=ids[at+offset]
            else:return None
            if dst==i:return None
            out.add((i,role,dst))
    return frozenset(out)

LITERALS=set()
def evaluate(rows,lex,bank,config,details=False):
    n=correct=emitted=unsupported=0;by=defaultdict(Counter);times=[]
    for text,lf,family in rows:
        n+=1;g=by[family];g['n']+=1
        try:w,l,expected=graph(text,lf)
        except (ValueError,IndexError):unsupported+=1;g['unsupported_gold']+=1;continue
        t=time.perf_counter_ns();pred=predict(text,lex,bank,*config);times.append((time.perf_counter_ns()-t)/1000)
        if pred is None:continue
        emitted+=1;g['emitted']+=1
        # Require predicate identity as well as graph edges, never just the
        # correct abstract shape. Proper-name constants are checked too.
        actual={i:lex[w[i]] for i in slots(encode(w,lex))}
        if pred==expected and actual==l:correct+=1;g['correct']+=1
    result=dict(n=n,correct=correct,emitted=emitted,unsupported_gold=unsupported,accuracy=correct/n,precision=correct/emitted if emitted else None,median_us=statistics.median(times) if times else None)
    if details:result['families']=dict(by)
    return result

def main():
    out=ROOT/'graph-campaign.json';assert not out.exists()
    train=load('train');lex,data=acquire(train);LITERALS.update(w for words,l,g in data for i,w in enumerate(words) if i not in l)
    bank=fit(lex,data);dev=load('dev');configs=[('whole',0,False),('whole',0,True)]+[('local',r,s) for r in range(1,7) for s in (False,True)]
    devscores=[]
    for config in configs:
        result=evaluate(dev,lex,bank,config);devscores.append(dict(config=config,**result));print(json.dumps(dict(event='dev',config=config,**result)),flush=True)
    chosen=max((r for r in devscores if r['config'][0]=='local'),key=lambda r:(r['correct'],-r['emitted']))['config'];print('chosen',chosen,flush=True)
    # Freeze choice using dev alone, before the test/gen scoring pass.
    summaries=[]
    for split in ('test','gen'):
        rows=load(split)
        for config in [('whole',0,False),chosen]:
            s=dict(split=split,config=config,**evaluate(rows,lex,bank,config,True));summaries.append(s);print(json.dumps(dict(event='result',**s)),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(dev=devscores,chosen=chosen,results=summaries),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
