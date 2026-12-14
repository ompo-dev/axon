"""Unlabeled sensory events grow reusable concepts; test compositional analogy.

No gradient, tokenizer, attention, latent labels, or true motif count in learner.
Simulator supplies binary sensor vectors and before/after intervention pairs.
The test is synthetic and the sparse OR world is an explicit inductive bias.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import time
from pathlib import Path
import numpy as np

SEED=20261214
OUT=Path('.axon-memory/m1-event-morphogenesis-20261214')

def emit(**v):print(json.dumps(v),flush=True)

class World:
    def __init__(self,rng,n=24,d=192):
        self.rng=rng;self.n=n;self.d=d;self.motifs=np.zeros((n,d),bool)
        for a in self.motifs:a[rng.choice(d,10,replace=False)]=True
    def scene(self,ids,noise=0.):
        x=np.any(self.motifs[list(ids)],axis=0) if ids else np.zeros(self.d,bool)
        return x^(self.rng.random(self.d)<noise) if noise else x
    def pair(self,k,noise):
        ids=set(self.rng.choice(self.n,k,replace=False).tolist());j=int(self.rng.integers(self.n));after=ids^{j}
        return self.scene(ids,noise),self.scene(after,noise)

class Tissue:
    def __init__(self,d,gate=.38,cap=64,plastic=True):
        self.d=d;self.gate=gate;self.cap=cap;self.plastic=plastic;self.votes=[];self.count=[];self.births=0
    def prototypes(self):
        if not self.votes:return np.zeros((0,self.d),bool)
        return np.array([v>=max(1,int(np.ceil(n*.45))) for v,n in zip(self.votes,self.count)])
    def event(self,delta):
        if delta.sum()<3:return
        p=self.prototypes();inter=(p&delta).sum(1);union=(p|delta).sum(1);scores=inter/np.maximum(union,1);j=int(scores.argmax()) if len(p) else -1
        if j<0 or scores[j]<self.gate:
            if len(p)<self.cap:self.votes.append(delta.astype(np.uint16));self.count.append(1);self.births+=1
        elif self.plastic:
            if self.count[j]>=200:self.votes[j]//=2;self.count[j]//=2
            self.votes[j]+=delta;self.count[j]+=1
    def observe(self,before,after):
        self.event(after&~before);self.event(before&~after)
    def consolidate(self):
        # Sparse stable circuits survive; merge nearly identical mature circuits.
        p=self.prototypes();keep=[]
        for j in sorted(range(len(p)),key=lambda j:-self.count[j]):
            if self.count[j]<3 or p[j].sum()<3:continue
            if any((p[j]&p[k]).sum()/max(1,(p[j]|p[k]).sum())>.7 for k in keep):continue
            keep.append(j)
        return p[keep]
    def bytes(self):return sum(v.nbytes for v in self.votes)+2*len(self.count)

def decode(x,p):
    # Local competition: one assembly wins by explaining uncovered evidence.
    covered=np.zeros_like(x);active=[]
    if not len(p):return np.array([],int)
    for _ in range(16):
        new=(p&x&~covered).sum(1);bad=(p&~x).sum(1);score=new-1.5*bad-1.5
        score[active]=-np.inf;j=int(score.argmax())
        if score[j]<=0:break
        active.append(j);covered|=p[j]
    return np.array(active,int)

def render(ids,p,d):return np.any(p[list(ids)],axis=0) if len(ids) else np.zeros(d,bool)
def f1(x,y):return float(2*(x&y).sum()/max(1,x.sum()+y.sum()))

def analogy(a,b,c,p):
    aa=set(decode(a,p));bb=set(decode(b,p));cc=set(decode(c,p));return render((cc-(aa-bb))|(bb-aa),p,len(c))

def run(seed):
    rng=np.random.default_rng(SEED+seed);w=World(rng);examples=[];models=[Tissue(w.d),Tissue(w.d,plastic=False)]
    for _ in range(192):
        a,b=w.pair(int(rng.integers(0,3)),.004);examples.append(a);examples.append(b)
        for m in models:m.observe(a,b)
    p=models[0].consolidate();frozen=models[1].prototypes();random=np.zeros_like(p)
    for a in random:a[rng.choice(w.d,10,replace=False)]=True
    flat=np.array(examples);lib={'grown':p,'frozen':frozen,'random':random};records=[]
    # Oracle motif similarity is diagnostic only, never used for birth or decoding.
    purity=[max((f1(a,b) for b in w.motifs),default=0.) for a in p]
    coverage=[max((f1(a,b) for b in p),default=0.) for a in w.motifs]
    for k in (3,5,7):
        for noisy in (False,True):
            for _ in range(40):
                j=int(rng.integers(w.n));others=[v for v in range(w.n) if v!=j];a=set(rng.choice(others,2,replace=False).tolist());c=set(rng.choice(others,k,replace=False).tolist());
                if rng.random()<.5:a.add(j);c.add(j)
                b=a^{j};d=c^{j};noise=.008 if noisy else 0.
                x,y,z=[w.scene(v,noise) for v in (a,b,c)];target=w.scene(d);observed=w.scene(c)
                # Target is never passed to the inference algorithm.
                direct=(z&~(x&~y))|(y&~x)
                best=int(np.argmax(2*(flat&z).sum(1)/np.maximum(1,flat.sum(1)+z.sum())))
                for name,estimate in [('direct-delta',direct),('nearest-episode',flat[best]),*[(name,analogy(x,y,z,q)) for name,q in lib.items()]]:
                    records.append(dict(seed=seed,k=k,noisy=noisy,method=name,f1=f1(estimate,target),exact=bool(np.array_equal(estimate,target))))
                # Test reconstruction separately so correct output isn't confused with causal change.
                for name,q in lib.items():
                    est=render(decode(z,q),q,w.d);records.append(dict(seed=seed,k=k,noisy=noisy,method=name+'-reconstruction',f1=f1(est,observed),exact=bool(np.array_equal(est,observed))))
    return dict(seed=seed,births=models[0].births,concepts=len(p),frozen=len(frozen),purity=float(np.mean(purity)) if purity else 0.,coverage=float(np.mean(coverage)),perfect_concepts=sum(v==1. for v in coverage),plastic_bytes=models[0].bytes(),packed_bytes=len(p)*((w.d+7)//8)),records

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();worlds=[];records=[]
    for seed in range(16):
        w,r=run(seed+10000);worlds.append(w);records.extend(r)
        if seed%4==0:emit(event='progress',**w)
    with (OUT/'records.json').open('x') as f:json.dump(dict(worlds=worlds,records=records),f,separators=(',',':'))
    emit(event='growth',seeds=len(worlds),**{k:float(np.mean([w[k] for w in worlds])) for k in ('births','concepts','frozen','purity','coverage','perfect_concepts','plastic_bytes','packed_bytes')})
    for k in (3,5,7):
        for noisy in (False,True):
            for name in sorted({r['method'] for r in records}):
                a=[r for r in records if (r['k'],r['noisy'],r['method'])==(k,noisy,name)];emit(event='evaluation',k=k,noisy=noisy,method=name,n=len(a),f1=float(np.mean([r['f1'] for r in a])),exact=sum(r['exact'] for r in a))
    emit(event='completed',records=len(records),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
