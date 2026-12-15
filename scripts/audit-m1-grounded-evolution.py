"""Grounded neural span learner, evolutionary selection and retention audit.

No pretrained model, no external inference. Python/NumPy research only.
Source: nunorc/squad-v1.1-pt; run from repository root.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path('.axon-memory/m1-grounded-language-20261211')
SEED=20261211
SOURCE={'train':'3ffd847d1a210836f5d3c5b6ee3d93dbc873eece463738820158dc721b67ed2f',
        'dev':'cc27ce3bba8b06056bdd1c042944beb9cc926f21f53b47f21760989be9aa90cf'}
WORD=re.compile(r'\w+|[^\w\s]',re.UNICODE)
MAX=320
MAXSPAN=8
NEG=47

def emit(**k): print(json.dumps(k,ensure_ascii=True),flush=True)
def hash_int(s): return int.from_bytes(hashlib.blake2s(s.encode(),digest_size=4).digest(),'little')
def load(name):
    data=(ROOT/(name+'.json')).read_bytes()
    assert hashlib.sha256(data).hexdigest()==SOURCE[name]
    rows=[]
    for doc in json.loads(data)['data']:
        for p in doc['paragraphs']:
            for q in p['qas']:
                rows.append((doc['title'],p['context'],q['question'],tuple(a['text'] for a in q['answers']),q['id']))
    return rows

def norm(s): return tuple(x.lower() for x in WORD.findall(s) if x.isalnum())
def f1(a,b):
    a,b=norm(a),norm(b)
    common=sum((Counter(a)&Counter(b)).values())
    return 2*common/max(1,len(a)+len(b))

def prepare(row, idf):
    title,context,question,answers,key=row
    matches=list(WORD.finditer(context))[:MAX]
    words=[m.group() for m in matches]; n=len(words)
    if not n: return None
    q=WORD.findall(question.lower()); qs=set(q)
    low=[w.lower() for w in words]
    weight=np.array([idf.get(w,1.) if w in qs and w.isalnum() else 0. for w in low],np.float32)
    total=max(1.,sum(idf.get(w,1.) for w in qs if w.isalnum()))
    overlap=(weight>0).astype(np.float32)
    caps=np.array([w[0].isupper() for w in words],np.float32)
    digits=np.array([any(c.isdigit() for c in w) for w in words],np.float32)
    punct=np.array([not any(c.isalnum() for c in w) for w in words],np.float32)
    shape=np.stack([caps,digits,punct,overlap,np.minimum([len(w) for w in words],20)/20],axis=1).astype(np.float32)
    # Sentence-level evidence and nearest overlapping words in either direction.
    sen=np.zeros(n,np.float32); start=0
    for i,w in enumerate(words):
        if w in ('.','!','?',';') or i==n-1:
            sen[start:i+1]=sum({low[j]:weight[j] for j in range(start,i+1)}.values())/total
            start=i+1
    left=np.zeros(n,np.float32);right=left.copy();last=-1000
    for i in range(n):
        if overlap[i]: last=i
        left[i]=1/(1+i-last)
    last=n+1000
    for i in range(n-1,-1,-1):
        if overlap[i]: last=i
        right[i]=1/(1+last-i)
    s=np.repeat(np.arange(n),MAXSPAN); e=s+np.tile(np.arange(1,MAXSPAN+1),n)
    ok=e<=n;s=s[ok];e=e[ok]; l=e-s; t=e-1
    prefix=np.vstack([np.zeros(5,np.float32),shape.cumsum(axis=0)])
    avg=(prefix[e]-prefix[s])/l[:,None]
    local=np.stack([np.roll(weight,k) for k in (-5,-4,-3,-2,-1,1,2,3,4,5)],axis=1)
    for k in range(5):
        local[n-(5-k):,k]=0; local[:k+1,k+5]=0
    local/=total
    # Contextual morphology, not hard-coded answer type rules.
    a=np.maximum(s-1,0);b=np.minimum(e,n-1)
    f=np.column_stack([np.ones(len(s)),l/MAXSPAN,s/max(n,1),sen[s],sen[t],left[s],right[t],
        shape[s],shape[t],avg,shape[a],shape[b],local[s],local[t],
        (s==0),(e==n),np.maximum(left[t],right[s])]).astype(np.float32)
    # Learned opaque question cues. Hashes distinguish interrogative and content
    # tokens; candidate type/position interactions are learned by neural weights.
    cue=np.zeros(32,np.float32)
    for i,w in enumerate(q[:3]): cue[hash_int(str(i)+':'+w)%32]+=1
    for w in q: cue[hash_int('q:'+w)%32]+=.25
    cue/=max(np.linalg.norm(cue),1e-8)
    f=np.column_stack([f,np.repeat(cue[None,:],len(s),axis=0)])
    gold=set(norm(x) for x in answers); gold.discard(())
    y=np.zeros(len(s),bool)
    # Match the actual text, not the unreliable translated answer_start.
    for i,(a,b) in enumerate(zip(s,e)):
        if tuple(x for x in low[a:b] if x.isalnum()) in gold:y[i]=True
    baseline=3*sen[s]+.3*(left[s]+right[t])-.4*avg[:,3]+.15*avg[:,0]-.15*l-.5*avg[:,2]
    return f,s,e,y,baseline,matches

def sample(row,idf,rng):
    p=prepare(row,idf)
    if p is None or not p[3].any():return None
    f,s,e,y,base,_=p
    pos=int(rng.choice(np.flatnonzero(y)))
    neg=np.flatnonzero(~y)
    if not len(neg):return None
    hard=neg[np.argsort(base[neg])[-min(24,len(neg)):]]
    ix=np.r_[pos,hard,rng.choice(neg,size=NEG-len(hard),replace=True)]
    return f[ix]

class Net:
    def __init__(self,d,n,seed):
        r=np.random.default_rng(seed);self.n=n
        self.a=r.normal(0,.1,(d,n)).astype(np.float32)
        self.b=np.zeros(n,np.float32);self.o=r.normal(0,.1,n).astype(np.float32)
        self.lin=np.zeros(d,np.float32)
    def score(self,x):return x@self.lin+np.tanh(x@self.a+self.b)@self.o
    def grow(self,n,seed):
        assert n>=self.n
        c=Net(len(self.lin),n,seed);c.lin[:]=self.lin;c.a[:,:self.n]=self.a
        c.b[:self.n]=self.b;c.o[:self.n]=self.o;c.o[self.n:]=0
        return c
    def train(self,x,lr):
        z=np.tanh(x@self.a+self.b);v=x@self.lin+z@self.o
        p=np.exp(v-v.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True);p[:,0]-=1;p/=len(x)
        flat=x.reshape(-1,x.shape[-1]);g=p.ravel();h=z.reshape(-1,self.n)
        dz=g[:,None]*self.o*(1-h*h)
        self.lin-=lr*(flat.T@g+1e-4*self.lin);self.o-=lr*(h.T@g+1e-4*self.o)
        self.a-=lr*(flat.T@dz+1e-4*self.a);self.b-=lr*dz.sum(axis=0)
    def size(self):return sum(x.nbytes for x in (self.a,self.b,self.o,self.lin))
    def save(self,p):
        with p.open('xb') as f:np.savez_compressed(f,a=self.a,b=self.b,o=self.o,lin=self.lin)

def eval_rows(rows,idf):
    return [(r,prepare(r,idf)) for r in rows]

def evaluate(model,rows):
    hits=0;soft=0.;available=0;examples=[];margins=[]
    for row,p in rows:
        if p is None:continue
        f,s,e,y,base,m=p
        available+=int(y.any())
        scores=base if model is None else model.score(f)
        i=int(scores.argmax());a=row[1][m[s[i]].start():m[e[i]-1].end()]
        correct=int(norm(a) in {norm(x) for x in row[3]});hits+=correct
        soft+=max(f1(a,b) for b in row[3]); margins.append(float(scores[i]-np.partition(scores,-2)[-2]) if len(scores)>1 else 0.)
        if len(examples)<5:examples.append(dict(question=row[2],answer=a,gold=row[3],exact=correct))
    n=len(rows)
    return dict(n=n,exact=hits,f1=soft/n,oracle=available,examples=examples)

def summary(model,rows):
    r=evaluate(model,rows);r.pop('examples');return r

def main():
    rng=np.random.default_rng(SEED)
    train=load('train');dev=load('dev')
    fit=[r for r in train if hash_int(r[0])%10<8];valid=[r for r in train if hash_int(r[0])%10>=8]
    assert not ({r[0] for r in fit}&{r[0] for r in valid})
    def choose(r,n):return [r[i] for i in rng.choice(len(r),min(n,len(r)),replace=False)]
    fit=choose(fit,6000);valid=choose(valid,500)
    # Fit-only document frequencies, no dev statistics used for training.
    df=Counter(w for p in {r[1] for r in fit} for w in set(WORD.findall(p.lower())))
    idf={w:float(np.log1p(6000/(1+n))) for w,n in df.items()}
    emit(event='source',train_total=len(train),dev_total=len(dev),sample_fit=len(fit),selection=len(valid),source=SOURCE)
    start=time.perf_counter();data=[]
    for r in fit:
        x=sample(r,idf,rng)
        if x is not None:data.append(x)
    x=np.stack(data);sel=eval_rows(valid,idf)
    emit(event='prepared',examples=len(x),feature_dim=x.shape[-1],seconds=time.perf_counter()-start)
    base=summary(None,sel);emit(event='baseline',selection=base)
    # Sequential exposure; autonomous choice of capacity and learning rate.
    # A fixed old reference slice gates catastrophic forgetting.
    initial=Net(x.shape[-1],2,SEED);parent=initial
    old=sel[:125];recent=sel[125:];best_old=0.;exposed=0
    for gen,chunk in enumerate(np.array_split(x,6)):
        t=time.perf_counter();history=x[:exposed];exposed+=len(chunk)
        replay=history[rng.choice(len(history),min(len(history),len(chunk)//2),replace=False)] if len(history) else history
        pool=np.concatenate([chunk,replay]);order=np.concatenate([rng.permutation(len(pool)) for _ in range(4)])
        candidates=[(parent.n,.06),(parent.n,.025),(min(parent.n*2,64),.06)]
        scored=[]
        for j,(n,lr) in enumerate(candidates):
            c=parent.grow(n,SEED+gen*3+j)
            assert np.max(np.abs(c.score(x[:2])-parent.score(x[:2])))<1e-5
            for k in range(0,len(order),16):c.train(pool[order[k:k+16]],lr)
            a,b=summary(c,old),summary(c,recent)
            score=.25*a['f1']+.75*b['f1']
            admissible=a['f1']>=best_old-.015
            scored.append((score,n,c,a,b,admissible))
            emit(event='candidate',gen=gen,n=n,lr=lr,bytes=c.size(),old=a,recent=b,score=score,admissible=admissible)
        pa,pb=summary(parent,old),summary(parent,recent)
        parent_score=.25*pa['f1']+.75*pb['f1']
        eligible=[v for v in scored if v[5] and v[0]>parent_score+.0005]
        if eligible:
            v=max(eligible,key=lambda z:(z[0],-z[1]));parent=v[2];best_old=max(best_old,v[3]['f1'])
        emit(event='generation',gen=gen,n=parent.n,bytes=parent.size(),retained=summary(parent,old),recent=summary(parent,recent),
             accepted=bool(eligible),exposed=exposed,population_examples=3*len(order),seconds=time.perf_counter()-t)
    parent.save(ROOT/'grounded-neurons.npz')
    with (ROOT/'idf.json').open('x',encoding='utf-8') as f:json.dump(idf,f,ensure_ascii=False)
    # Official development not used for model choice; includes absent gold spans.
    evaluation=eval_rows(choose(dev,1000),idf)
    emit(event='final',baseline=evaluate(None,evaluation),evolved=evaluate(parent,evaluation),neurons=parent.n,bytes=parent.size())
    # Swap whole documents: evidence-specific answers must change; no factual
    # accuracy claim for this unsupported negative control.
    swapped=[]
    for i,(r,_) in enumerate(evaluation[:100]):
        other=evaluation[(i+500)%len(evaluation)][0]
        z=(other[0],other[1],r[2],r[3],r[4]);swapped.append((z,prepare(z,idf)))
    emit(event='wrong_evidence',result=evaluate(parent,swapped))

def advanced_prepare(row,idf):
    p=prepare(row,idf)
    if p is None:return None
    f,s,e,y,base,m=p
    words=[v.group().lower() for v in m];n=len(words)
    q=WORD.findall(row[2].lower());qs=set(q)
    # Local alignment with an evidence-weighted character-prefix fallback.
    stems={v[:5] for v in qs if len(v)>=5 and v.isalnum()}
    qweight={v:idf.get(v,1.) for v in qs if v.isalnum()}
    denom=max(1.,sum(qweight.values()))
    weights=np.array([qweight.get(v,0.) for v in words],np.float32)/denom
    stem=np.array([v[:5] in stems and len(v)>=5 for v in words],np.float32)
    # Strongest lexical anchor on each side; nearby exact words matter more.
    def proximity(a,d):
        out=np.zeros(n,np.float32)
        for i in range(n):
            lo,hi=(max(0,i-12),i+1) if d<0 else (i,min(n,i+13))
            out[i]=max((a[j]/(1+abs(i-j)) for j in range(lo,hi)),default=0.)
        return out
    left=proximity(weights,-1);right=proximity(weights,1)
    pref=np.r_[0.,stem.cumsum()];wp=np.r_[0.,weights.cumsum()]
    t=e-1
    ext=np.column_stack([left[s],right[t],left[t],right[s],(pref[e]-pref[s])/(e-s),
                         wp[e]-wp[s],stem[s],stem[t],
                         np.array([idf.get(v,1.) for v in words])[s]/10,
                         np.array([idf.get(v,1.) for v in words])[t]/10])
    # Keep question cues at the tail, not in candidate-only features.
    f=np.column_stack([f[:,:-32],ext,f[:,-32:]]).astype(np.float32)
    return f,s,e,y,base,m


class ContextNet:
    def __init__(self,d,n,seed):
        self.n=n;self.d=d-32;r=np.random.default_rng(seed)
        self.p=dict(a=r.normal(0,.07,(d,n)).astype(np.float32),b=np.zeros(n,np.float32),
                    o=r.normal(0,.07,n).astype(np.float32),lin=np.zeros(self.d,np.float32),
                    cross=np.zeros((32,self.d),np.float32))
        self.m={k:np.zeros_like(v) for k,v in self.p.items()};self.v={k:np.zeros_like(v) for k,v in self.p.items()};self.step=0
    def forward(self,x):
        p=self.p;f=x[...,:self.d];q=x[...,self.d:];h=np.tanh(x@p['a']+p['b'])
        return f@(p['lin'])+np.sum((q@p['cross'])*f,axis=-1)+h@p['o'],h
    def score(self,x):return self.forward(x)[0]
    def grow(self,n,seed):
        c=ContextNet(self.d+32,n,seed)
        for dst,src in ((c.p,self.p),(c.m,self.m),(c.v,self.v)):
            for k in ('lin','cross'):dst[k][:]=src[k]
            dst['a'][:,:self.n]=src['a'];dst['b'][:self.n]=src['b'];dst['o'][:self.n]=src['o'];dst['o'][self.n:]=0
        c.step=self.step;return c
    def train(self,x,lr):
        p=self.p;z,h=self.forward(x);g=np.exp(z-z.max(axis=1,keepdims=True));g/=g.sum(axis=1,keepdims=True);g[:,0]-=1;g/=len(x)
        x=x.reshape(-1,x.shape[-1]);h=h.reshape(-1,self.n);g=g.ravel();f=x[:,:self.d];q=x[:,self.d:];gf=g[:,None]*f
        dh=g[:,None]*p['o']*(1-h*h)
        grad=dict(a=x.T@dh,b=dh.sum(axis=0),o=h.T@g,lin=gf.sum(axis=0),cross=q.T@gf)
        self.step+=1
        for k,d in grad.items():
            d=d+1e-4*p[k];self.m[k]=.9*self.m[k]+.1*d;self.v[k]=.999*self.v[k]+.001*d*d
            p[k]-=lr*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.v[k]/(1-.999**self.step))+1e-8)
    def size(self):return sum(v.nbytes for v in self.p.values())
    def save(self,path):
        with path.open('xb') as f:np.savez_compressed(f,**self.p,step=self.step,**{'m_'+k:v for k,v in self.m.items()},**{'v_'+k:v for k,v in self.v.items()})


def advanced_sample(row,idf,rng):
    p=advanced_prepare(row,idf)
    if p is None or not p[3].any():return None
    f,s,e,y,base,_=p;pos=int(rng.choice(np.flatnonzero(y)));neg=np.flatnonzero(~y)
    if not len(neg):return None
    near=neg[np.argsort(abs(s[neg]-s[pos])+abs(e[neg]-e[pos]))[:min(15,len(neg))]]
    hard=neg[np.argsort(base[neg])[-min(16,len(neg)):]]
    ix=np.r_[pos,near,hard,rng.choice(neg,size=NEG-len(near)-len(hard),replace=True)]
    return f[ix]


def evidence_features(q,p,idf):
    q={w for w in norm(q)};d=set(norm(p));w={v:idf.get(v,1.) for v in q};total=max(1.,sum(w.values()))
    overlap=sum(w[v] for v in q&d)/total
    rare=[v for v in q if w[v]>2];rare_overlap=sum(v in d for v in rare)/max(1,len(rare))
    local=max((sum(w[v] for v in q&set(norm(s)))/total for s in re.split(r'[.!?;]',p)),default=0.)
    return [1.,overlap,rare_overlap,local,len(q&d)/max(1,len(q))]


def evidence_gate(fit,sel,dev,idf):
    def features(rows):
        a=np.array([evidence_features(r[2],r[1],idf) for r in rows],np.float32)
        b=np.array([evidence_features(r[2],rows[(i+len(rows)//2)%len(rows)][1],idf) for i,r in enumerate(rows)],np.float32)
        return a,b
    a,b=features(fit[:3000]);x=np.vstack([a,b]);y=np.r_[np.ones(len(a)),np.zeros(len(b))];w=np.zeros(x.shape[1]);
    for _ in range(400):
        p=1/(1+np.exp(-np.clip(x@w,-30,30)));w-=.5*(x.T@(p-y)/len(x)+.0001*w)
    a,b=features(sel);threshold=float(np.quantile(a@w,.10));c,d=features(dev)
    emit(event='evidence_gate',threshold=threshold,selection_true=int(np.sum(a@w>=threshold)),selection_false=int(np.sum(b@w>=threshold)),selection_n=len(a),
         dev_true=int(np.sum(c@w>=threshold)),dev_wrong_rejected=int(np.sum(d@w<threshold)),dev_n=len(c))
    return w,threshold


def advanced():
    rng=np.random.default_rng(SEED);train=load('train');dev=load('dev')
    fit=[r for r in train if hash_int(r[0])%10<8];valid=[r for r in train if hash_int(r[0])%10>=8]
    def choose(r,n):return [r[i] for i in rng.choice(len(r),min(n,len(r)),replace=False)]
    fit=choose(fit,6000);valid=choose(valid,500)
    df=Counter(w for p in {r[1] for r in fit} for w in set(WORD.findall(p.lower())))
    idf={w:float(np.log1p(6000/(1+n))) for w,n in df.items()}
    start=time.perf_counter();data=[]
    for r in fit:
        x=advanced_sample(r,idf,rng)
        if x is not None:data.append(x)
    x=np.stack(data);sel=[(r,advanced_prepare(r,idf)) for r in valid];emit(event='advanced_prepared',examples=len(x),features=x.shape[-1],seconds=time.perf_counter()-start)
    parent=ContextNet(x.shape[-1],4,SEED);old=sel[:125];recent=sel[125:];best_old=0.;exposed=0
    for gen,chunk in enumerate(np.array_split(x,6)):
        start=time.perf_counter();history=x[:exposed];exposed+=len(chunk)
        replay=history[rng.choice(len(history),min(len(history),len(chunk)//2),replace=False)] if len(history) else history
        pool=np.concatenate([chunk,replay]);order=np.concatenate([rng.permutation(len(pool)) for _ in range(6)])
        results=[]
        for j,(n,lr) in enumerate([(parent.n,.003),(parent.n,.001),(min(64,parent.n*2),.003)]):
            c=parent.grow(n,SEED+gen*3+j);assert np.max(abs(c.score(x[:2])-parent.score(x[:2])))<1e-5
            for k in range(0,len(order),32):c.train(pool[order[k:k+32]],lr)
            a,b=summary(c,old),summary(c,recent);score=.25*a['f1']+.75*b['f1'];ok=a['f1']>=best_old-.015
            results.append((score,n,c,a,b,ok));emit(event='advanced_candidate',gen=gen,n=n,lr=lr,old=a,recent=b,score=score,admissible=ok)
        pa,pb=summary(parent,old),summary(parent,recent);before=.25*pa['f1']+.75*pb['f1']
        good=[v for v in results if v[5] and v[0]>before+.0005]
        if good:
            w=max(good,key=lambda v:(v[0],-v[1]));parent=w[2];best_old=max(best_old,w[3]['f1'])
        emit(event='advanced_generation',gen=gen,neurons=parent.n,bytes=parent.size(),old=summary(parent,old),recent=summary(parent,recent),accepted=bool(good),seconds=time.perf_counter()-start)
    # Use an independent deterministic subset of the already-consumed official dev; not a fresh reserve.
    dev=choose(dev,1000);rows=[(r,advanced_prepare(r,idf)) for r in dev]
    result=evaluate(parent,rows);emit(event='advanced_final',result=result,bytes=parent.size(),neurons=parent.n)
    w,threshold=evidence_gate(fit,valid,dev,idf)
    supported=[(r,p) for r,p in rows if np.dot(evidence_features(r[2],r[1],idf),w)>=threshold]
    emit(event='advanced_abstention',coverage=len(supported),total=len(rows),result=evaluate(parent,supported))
    parent.save(ROOT/'grounded-context-neurons.npz')
    with (ROOT/'gate.json').open('x') as f:json.dump(dict(w=w.tolist(),threshold=threshold),f)


if __name__=='__main__':
    if sys.argv[1:]==['--advanced']:advanced()
    else:main()
