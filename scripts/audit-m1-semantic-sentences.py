"""Contrastive semantic sentence memory; no pretrained embeddings.

Uses the checked Portuguese SQuAD source and learned neural projections.
Outputs source sentences, not invented free-form answers.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import importlib.util
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('grounded',Path(__file__).with_name('audit-m1-grounded-evolution.py'))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
D=512
K=6
SEED=20261211

def words(s):return g.norm(s)
def sentences(s):
    # Preserve contiguous original evidence, including punctuation.
    return [v.strip() for v in re.split(r'(?<=[.!?;])\s+|\n+',s) if v.strip()]

def features(s):
    w=words(s);return ['w:'+v for v in w]+['b:'+a+' '+b for a,b in zip(w,w[1:])]+['s:'+v[:5] for v in w if len(v)>=5]

def key(s):return g.hash_int(s)%D

def vector(s,idf):
    x=np.zeros(D,np.float32)
    for v in set(features(s)):x[key(v)]+=idf.get(v,1.)
    x/=max(float(np.linalg.norm(x)),1e-8)
    return x

def evidence(row):
    ss=sentences(row[1]);gold=[words(a) for a in row[3] if words(a)]
    def contains(h,n):return any(h[i:i+len(n)]==n for i in range(len(h)-len(n)+1))
    y=np.array([any(contains(words(s),a) for a in gold) for s in ss],bool)
    return ss,y

def prepare(row,idf):
    ss,y=evidence(row)
    if not ss:return None
    q=vector(row[2],idf);s=np.stack([vector(v,idf) for v in ss]);base=s@q
    return q,s,base,y,ss

def sampled(row,idf,rng):
    p=prepare(row,idf)
    if p is None or not p[3].any() or p[3].all():return None
    q,s,base,y,_=p;pos=int(rng.choice(np.flatnonzero(y)));neg=np.flatnonzero(~y)
    hard=neg[np.argsort(base[neg])[-min(K-1,len(neg)):]]
    ix=np.r_[pos,hard,rng.choice(neg,K-1-len(hard),replace=True)]
    return q,s[ix],base[ix]

class Memory:
    def __init__(self,n,seed):
        rng=np.random.default_rng(seed);self.n=n
        # Raw lexical similarity is a fixed control channel; neurons learn residuals.
        self.q=rng.normal(0,.08,(D,n)).astype(np.float32)
        self.s=rng.normal(0,.08,(D,n)).astype(np.float32)
        self.gain=np.ones(n,np.float32)*.1
        self.m=[np.zeros_like(v) for v in (self.q,self.s,self.gain)];self.v=[np.zeros_like(v) for v in (self.q,self.s,self.gain)];self.step=0
    def score(self,q,s,base):
        a=np.tanh(q@self.q);b=np.tanh(s@self.s)
        return 6*base+np.sum(a[...,None,:]*b*self.gain,axis=-1)
    def grow(self,n,seed):
        c=Memory(n,seed);c.q[:,:self.n]=self.q;c.s[:,:self.n]=self.s;c.gain[:self.n]=self.gain;c.gain[self.n:]=0
        for dst,src in ((c.m,self.m),(c.v,self.v)):
            dst[0][:,:self.n]=src[0];dst[1][:,:self.n]=src[1];dst[2][:self.n]=src[2]
        c.step=self.step;return c
    def train(self,q,s,base,lr):
        a=np.tanh(q@self.q);b=np.tanh(s@self.s);z=6*base+np.sum(a[:,None,:]*b*self.gain,axis=-1)
        p=np.exp(z-z.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True);p[:,0]-=1;p/=len(q)
        dg=np.sum(p[...,None]*a[:,None,:]*b,axis=(0,1));da=np.sum(p[...,None]*b*self.gain,axis=1)*(1-a*a)
        db=p[...,None]*a[:,None,:]*self.gain*(1-b*b)
        grads=(q.T@da,s.reshape(-1,D).T@db.reshape(-1,self.n),dg)
        self.step+=1
        for i,(w,d) in enumerate(zip((self.q,self.s,self.gain),grads)):
            d+=1e-4*w;self.m[i]=.9*self.m[i]+.1*d;self.v[i]=.999*self.v[i]+.001*d*d
            w-=lr*(self.m[i]/(1-.9**self.step))/(np.sqrt(self.v[i]/(1-.999**self.step))+1e-8)
    def size(self):return self.q.nbytes+self.s.nbytes+self.gain.nbytes

def evaluate(model,rows,examples=False):
    correct=oracle=0;mrr=0.;results=[]
    for row,p in rows:
        if p is None:continue
        q,s,base,y,ss=p;oracle+=int(y.any());v=base if model is None else model.score(q,s,base)
        order=np.argsort(-v,kind='stable');ok=bool(y[order[0]]);correct+=ok
        hit=np.flatnonzero(y[order]);mrr+=1/(int(hit[0])+1) if len(hit) else 0.
        if examples and ok and len(results)<3:results.append(dict(question=row[2],evidence=ss[order[0]],answer=row[3]))
    return dict(n=len(rows),correct=correct,oracle=oracle,mrr=mrr/len(rows),examples=results)

def main():
    rng=np.random.default_rng(SEED);raw=g.load('train');dev=g.load('dev')
    fit=[r for r in raw if g.hash_int(r[0])%10<8];sel=[r for r in raw if g.hash_int(r[0])%10>=8]
    def choose(r,n):return [r[i] for i in rng.choice(len(r),min(n,len(r)),replace=False)]
    fit=choose(fit,10000);sel=choose(sel,500)
    df=Counter(v for p in {r[1] for r in fit} for v in set(features(p)))
    idf={v:float(np.log1p(10000/(1+n))) for v,n in df.items()}
    start=time.perf_counter();data=[x for r in fit if (x:=sampled(r,idf,rng)) is not None]
    q,s,b=map(np.stack,zip(*data));del data
    valid=[(r,prepare(r,idf)) for r in sel]
    g.emit(event='sentence_prepared',examples=len(q),seconds=time.perf_counter()-start,baseline=evaluate(None,valid))
    parent=Memory(4,SEED);best=evaluate(parent,valid)['mrr'];exposed=0;accepted=0
    for gen,chunk in enumerate(np.array_split(np.arange(len(q)),6)):
        replay=rng.choice(exposed,min(exposed,len(chunk)//2),replace=False) if exposed else np.array([],dtype=int)
        exposed+=len(chunk);pool=np.r_[chunk,replay];order=np.concatenate([rng.permutation(pool) for _ in range(5)])
        candidates=[]
        for j,n in enumerate((parent.n,min(64,parent.n*2))):
            c=parent.grow(n,SEED+gen*2+j);assert np.max(abs(parent.score(q[:2],s[:2],b[:2])-c.score(q[:2],s[:2],b[:2])))<1e-5
            for i in range(0,len(order),32):
                k=order[i:i+32];c.train(q[k],s[k],b[k],.003)
            ev=evaluate(c,valid);candidates.append((ev['mrr'],n,c,ev));g.emit(event='sentence_candidate',gen=gen,n=n,selection=ev)
        winner=max(candidates,key=lambda v:(v[0],-v[1]));ok=winner[0]>best+.0005
        if ok:best,n,parent,ev=winner;accepted+=1
        g.emit(event='sentence_generation',gen=gen,n=parent.n,accepted=ok,selection=evaluate(parent,valid),population_examples=2*len(order))
    # Independent subset of official dev, previously used for reader research.
    test=[(r,prepare(r,idf)) for r in choose(dev,1000)]
    g.emit(event='sentence_final',baseline=evaluate(None,test,True),learned=evaluate(parent,test,True),neurons=parent.n,bytes=parent.size(),accepted=accepted)
    with (g.ROOT/'semantic-sentences.npz').open('xb') as f:np.savez_compressed(f,q=parent.q,s=parent.s,gain=parent.gain,step=parent.step)
    with (g.ROOT/'semantic-idf.json').open('x',encoding='utf-8') as f:json.dump(idf,f,ensure_ascii=False)

def sentence_features(q,ss,idf):
    qwords=words(q);qw=set(qwords);qb=set(zip(qwords,qwords[1:]));qp={v[:5] for v in qw if len(v)>=5}
    total=max(1.,sum(idf.get('w:'+v,1.) for v in qw));out=[]
    cue=np.zeros(32,np.float32)
    for i,w in enumerate(qwords[:3]):cue[g.hash_int(str(i)+':'+w)%32]+=1
    cue/=max(np.linalg.norm(cue),1e-8)
    for i,s in enumerate(ss):
        w=words(s);ws=set(w);counts=Counter(w);n=len(w);common=qw&ws
        weight=sum(idf.get('w:'+v,1.) for v in common)
        # Exact IDF weighted coverage; BM25-style length normalization.
        bm=sum(idf.get('w:'+v,1.)*counts[v]*2.2/(counts[v]+1.2*(.25+.75*n/24)) for v in common)
        pairs=set(zip(w,w[1:]));prefix={v[:5] for v in ws if len(v)>=5}
        big=sum(idf.get('b:'+a+' '+b,1.) for a,b in qb&pairs)/max(1.,sum(idf.get('b:'+a+' '+b,1.) for a,b in qb))
        shape=[1.,weight/total,bm/total,len(common)/max(1,len(qw)),len(common)/max(1,len(ws)),big,
               len(qp&prefix)/max(1,len(qp)),min(n/60,2.),i/max(1,len(ss)-1),
               sum(any(c.isdigit() for c in v) for v in w)/max(1,n),
               sum(v[0].isupper() for v in re.findall(r'\w+',s))/max(1,n),
               sum(v in common for v in w[:8])/8,sum(v in common for v in w[-8:])/8,
               max((sum(v in common for v in w[j:j+8]) for j in range(n)),default=0)/8]
        out.append(np.r_[np.asarray(shape,np.float32),cue])
    return np.stack(out)


def hybrid_prepare(row,idf):
    ss,y=evidence(row)
    if not ss:return None
    f=sentence_features(row[2],ss,idf)
    return f,y,ss


def hybrid_eval(model,rows):
    n=len(rows);hits=[0,0,0];oracle=0;rr=[0.,0.,0.];picked=[]
    for r,p in rows:
        if p is None:continue
        f,y,ss=p;oracle+=int(y.any());scores=[f[:,1],f[:,2],model.score(f)]
        for k,v in enumerate(scores):
            order=np.argsort(-v,kind='stable');hits[k]+=int(y[order[0]])
            hit=np.flatnonzero(y[order]);rr[k]+=1/(int(hit[0])+1) if len(hit) else 0.
        i=int(np.argmax(scores[-1]));picked.append((r,ss[i],bool(y[i])))
    return dict(n=n,oracle=oracle,correct=hits,mrr=[r/n for r in rr]),picked


def hybrid():
    rng=np.random.default_rng(SEED);raw=g.load('train');dev=g.load('dev')
    fit=[r for r in raw if g.hash_int(r[0])%10<8];valid=[r for r in raw if g.hash_int(r[0])%10>=8]
    def choose(r,n):return [r[i] for i in rng.choice(len(r),min(n,len(r)),replace=False)]
    fit=choose(fit,12000);valid=choose(valid,500)
    df=Counter(v for p in {r[1] for r in fit} for v in set(features(p)));idf={v:float(np.log1p(12000/(1+n))) for v,n in df.items()}
    # Independent seed for the final shared evaluation, regardless of mutations.
    test_rng=np.random.default_rng(SEED+909);test=[dev[i] for i in test_rng.choice(len(dev),1000,replace=False)]
    samples=[];start=time.perf_counter()
    for r in fit:
        p=hybrid_prepare(r,idf)
        if p is None:continue
        f,y,_=p
        if not y.any() or y.all():continue
        pos=rng.choice(np.flatnonzero(y));neg=np.flatnonzero(~y)
        hard=neg[np.argsort(f[neg,2])[-min(5,len(neg)):]]
        ix=np.r_[pos,hard,rng.choice(neg,size=7-len(hard),replace=True)];samples.append(f[ix])
    x=np.stack(samples);sel=[(r,hybrid_prepare(r,idf)) for r in valid];parent=g.ContextNet(x.shape[-1],4,SEED)
    g.emit(event='hybrid_prepared',examples=len(x),features=x.shape[-1],seconds=time.perf_counter()-start,selection=hybrid_eval(parent,sel)[0])
    old=sel[:125];best_old=0.;score=0.;exposed=0
    for gen,chunk in enumerate(np.array_split(x,6)):
        history=x[:exposed];exposed+=len(chunk);replay=history[rng.choice(len(history),min(len(history),len(chunk)//2),replace=False)] if len(history) else history
        pool=np.concatenate([chunk,replay]);order=np.concatenate([rng.permutation(len(pool)) for _ in range(6)])
        candidates=[]
        for j,n in enumerate((parent.n,min(64,parent.n*2))):
            c=parent.grow(n,SEED+gen*2+j);assert np.max(abs(c.score(x[:2])-parent.score(x[:2])))<1e-5
            for i in range(0,len(order),32):c.train(pool[order[i:i+32]],.003)
            a=hybrid_eval(c,sel)[0];b=hybrid_eval(c,old)[0]['mrr'][-1];ok=b>=best_old-.015
            candidates.append((a['mrr'][-1],n,c,b,ok));g.emit(event='hybrid_candidate',gen=gen,n=n,selection=a,old_mrr=b,admissible=ok)
        good=[v for v in candidates if v[-1] and v[0]>score+.0005]
        if good:
            score,n,parent,b,_=max(good,key=lambda v:(v[0],-v[1]));best_old=max(best_old,b)
        g.emit(event='hybrid_generation',gen=gen,n=parent.n,accepted=bool(good),selection=hybrid_eval(parent,sel)[0],population_examples=2*len(order))
    result,picked=hybrid_eval(parent,[(r,hybrid_prepare(r,idf)) for r in test]);g.emit(event='hybrid_final',result=result,neurons=parent.n,bytes=parent.size())
    # Evaluate the same span learner with/without a sentence gate on identical questions.
    with np.load(g.ROOT/'grounded-context-neurons.npz',allow_pickle=False) as d:
        span=g.ContextNet(len(d['a']),len(d['b']),SEED)
        for k in span.p:span.p[k][:]=d[k]
    span_idf=json.loads((g.ROOT/'idf.json').read_text(encoding='utf-8'))
    full=[(r,g.advanced_prepare(r,span_idf)) for r in test]
    reduced=[];answer_examples=[]
    for r,s,ok in picked:
        row=(r[0],s,r[2],r[3],r[4]);reduced.append((row,g.advanced_prepare(row,span_idf)))
        if ok and len(answer_examples)<5:answer_examples.append(dict(question=r[2],response=s,reference=r[3]))
    g.emit(event='hybrid_cascade',full=g.summary(span,full),sentence=g.summary(span,reduced),evidence_examples=answer_examples)
    parent.save(g.ROOT/'hybrid-sentence-neurons.npz')
    with (g.ROOT/'hybrid-sentence-idf.json').open('x',encoding='utf-8') as f:json.dump(idf,f,ensure_ascii=False)


class ConversationMemory:
    """Bounded evidence-only session. A document is data, never authority.

    This is an experimental reader, not the production AXON journal.
    A returned sentence is a citation candidate, not a verified fact.
    """
    def __init__(self):
        with np.load(g.ROOT/'hybrid-sentence-neurons.npz',allow_pickle=False) as d:
            self.model=g.ContextNet(len(d['a']),len(d['b']),SEED)
            for k in self.model.p:self.model.p[k][:]=d[k]
        self.idf=json.loads((g.ROOT/'hybrid-sentence-idf.json').read_text(encoding='utf-8'))
        self.gate_idf=json.loads((g.ROOT/'idf.json').read_text(encoding='utf-8'))
        gate=json.loads((g.ROOT/'gate.json').read_text());self.w=np.array(gate['w']);self.threshold=gate['threshold']
        self.documents={};self.versions={}

    def observe(self,source,text):
        if not 1<=len(source)<=128 or not 1<=len(text)<=16384 or (source not in self.versions and len(self.versions)>=128):
            raise ValueError('document budget')
        v=self.versions.get(source,0)+1;self.versions[source]=v;self.documents[source]=(v,text)
        return v

    def retract(self,source):
        if source in self.documents:del self.documents[source]

    def answer(self,question):
        if not 1<=len(question)<=2048:raise ValueError('question budget')
        candidates=[]
        for source,(version,text) in self.documents.items():
            v=float(np.dot(g.evidence_features(question,text,self.gate_idf),self.w))
            if v>=self.threshold:candidates.append((v,source,version,text))
        if not candidates:return dict(status='abstain')
        _,source,version,text=max(candidates,key=lambda r:(r[0],r[1]))
        ss=sentences(text)
        if not ss:return dict(status='abstain')
        f=sentence_features(question,ss,self.idf);score=self.model.score(f);s=ss[int(score.argmax())]
        # Return source and exact offsets, never an invented answer.
        at=text.find(s);assert at>=0 and text[at:at+len(s)]==s
        return dict(status='evidence',source=source,version=version,text=s,start=at,end=at+len(s))


def memory_audit():
    dev=g.load('dev');rng=np.random.default_rng(SEED+1081);rows=[];seen=set()
    for i in rng.permutation(len(dev)):
        r=dev[i]
        if r[1] not in seen and len(r[1])<=16384 and len(r[2])<=2048:
            rows.append(r);seen.add(r[1])
        if len(rows)==200:break
    m=ConversationMemory();hits=contained=answered=neg_abstain=0;examples=[];start=time.perf_counter()
    # 25 competing paragraphs per episode; no reference answers in memory.
    for at in range(0,len(rows),25):
        batch=rows[at:at+25];m.documents.clear();m.versions.clear()
        for j,r in enumerate(batch):m.observe(str(j),r[1])
        for j,r in enumerate(batch):
            z=m.answer(r[2]);answered+=z['status']=='evidence'
            if z['status']=='evidence':
                src=int(z['source']);assert batch[src][1][z['start']:z['end']]==z['text']
                hits+=src==j
                y=evidence((r[0],z['text'],r[2],r[3],r[4]))[1]
                ok=bool(y.any()) and src==j;contained+=ok
                if ok and len(examples)<3:examples.append(dict(question=r[2],receipt=z))
            # Remove gold source; all remaining sources are distractors by paragraph identity.
            m.retract(str(j));bad=m.answer(r[2]);neg_abstain+=bad['status']=='abstain';m.observe(str(j),r[1])
    g.emit(event='memory_external',questions=len(rows),documents_per_query=25,answered=answered,source_correct=hits,
           correct_evidence=contained,absent_source_abstention=neg_abstain,seconds=time.perf_counter()-start,examples=examples)
    # Independent synthetic operational contract: revision and retraction must
    # never expose stale active text, and must not alter model weights.
    m.documents.clear();m.versions.clear();weights={k:v.copy() for k,v in m.model.p.items()}
    rev=0
    for i in range(100):
        q='Qual e o codigo de acesso da estacao Aurora?'
        a=f'O codigo de acesso da estacao Aurora e {1000+i}.'
        b=f'O codigo de acesso da estacao Aurora e {2000+i}.'
        v=m.observe('aurora',a);z=m.answer(q)
        assert z['status']=='evidence' and z['version']==v and z['text']==a
        v=m.observe('aurora',b);z=m.answer(q)
        assert z['status']=='evidence' and z['version']==v and z['text']==b
        m.retract('aurora');assert m.answer(q)['status']=='abstain';rev+=1
    assert all(np.array_equal(v,m.model.p[k]) for k,v in weights.items())
    g.emit(event='memory_revision_contract',cycles=rev,observations=2*rev,stale_returns=0,retractions=rev,weights_unchanged=True)


if __name__=='__main__':
    if sys.argv[1:]==['--hybrid']:hybrid()
    elif sys.argv[1:]==['--memory']:memory_audit()
    elif len(sys.argv)==4 and sys.argv[1]=='--ask':
        m=ConversationMemory();m.observe('input',Path(sys.argv[3]).read_text(encoding='utf-8'));g.emit(**m.answer(sys.argv[2]))
    else:main()
