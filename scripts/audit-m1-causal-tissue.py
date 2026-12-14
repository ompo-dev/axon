"""Experimental local plasticity, causal intervention and composition.

Synthetic physics with unknown coefficients. Learners see typed graph topology,
state, interventions and next observations, not the hidden transition weights.
All evaluation worlds are generated independently; no natural-language claim.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import time
from pathlib import Path
import numpy as np

SEED=20261214
OUT=Path('.axon-memory/m1-causal-tissue-20261214')

def emit(**kw):print(json.dumps(kw),flush=True)

def topology(rng,n,kind):
    # Two labeled channels. Train homogeneous, test mixed and new connectivity.
    edges=np.zeros((2,n,n))
    for i in range(n):
        for j in rng.choice(np.delete(np.arange(n),i),min(n-1,3),replace=False):
            t=int(rng.integers(2)) if kind==2 else kind
            edges[t,i,j]=1/3
    return edges

def inputs(x,a,edges,mode):
    h,k=edges@x
    if mode=='untyped':h=h+k;k=np.zeros_like(h)
    cols=[np.ones_like(x),x,h,k,a]
    if mode!='linear':cols.extend([x*h,x*k,h*h,k*k,a*x,a*h,a*k,x*x])
    return np.stack(cols,axis=1)

class Law:
    def __init__(self,rng):
        # Coefficients are private to the simulator. Shared local rules, bounded
        # nonlinearity, unequal channel effects. No cross-channel product in v1.
        self.w=rng.uniform(-.20,.20,13);self.w[0]=rng.uniform(-.04,.04)
        self.w[1]=rng.uniform(.28,.48);self.w[2]=rng.uniform(.15,.35);self.w[3]=rng.uniform(-.35,-.15)
        self.w[4]=rng.uniform(.35,.60);self.w[9:12]*=.7
    def step(self,x,a,edges,shift=False):
        z=inputs(x,a,edges,'typed')@self.w
        if shift:z+=.35*(edges[0]@x)*(edges[1]@x)
        return np.clip(z,-1.,1.)

class Tissue:
    def __init__(self,mode,update):
        self.mode=mode;self.update=update;d=5 if mode=='linear' else 13
        self.w=np.zeros(d);self.p=np.eye(d)*100.;self.n=0
    def predict(self,x,a,e):return np.clip(inputs(x,a,e,self.mode)@self.w,-1.,1.)
    def uncertainty(self,x,a,e):
        f=inputs(x,a,e,self.mode);return float(np.log1p(np.einsum('ij,jk,ik->i',f,self.p,f).clip(0)).sum())
    def learn(self,x,a,e,y):
        # Shared local sufficient statistics, no recurrent backpropagation.
        for f,target in zip(inputs(x,a,e,self.mode),y):
            err=target-f@self.w
            if self.update=='rls':
                v=self.p@f;k=v/(1+f@v);self.w+=k*err;self.p-=np.outer(k,v);self.p=(self.p+self.p.T)*.5
            else:self.w+=.15*err*f/(1+f@f)
            self.n+=1
        assert np.isfinite(self.w).all() and np.isfinite(self.p).all()
    def size(self):return self.w.nbytes+(self.p.nbytes if self.update=='rls' else 0)

def actions(n):
    return [np.zeros(n)]+[np.eye(n)[i]*v for i in range(n) for v in (-1.,1.)]

def train(law,seed,active):
    rng=np.random.default_rng(seed);models=[Tissue('typed','rls'),Tissue('linear','rls'),Tissue('untyped','rls'),Tissue('typed','sgd')]
    n=8;errors=[]
    # Each intervention has identical exposure for all competing models.
    for t in range(24):
        e=topology(rng,n,t%2);x=rng.uniform(-.85,.85,n);choices=actions(n)
        # Random choice also sampled on active trajectory to match random stream.
        ix=int(rng.integers(len(choices)));a=max(choices,key=lambda v:models[0].uncertainty(x,v,e)) if active else choices[ix]
        y=law.step(x,a,e);errors.append(float(np.mean((models[0].predict(x,a,e)-y)**2)))
        for m in models:m.learn(x,a,e,y)
    return models,errors

def evaluate(law,models,seed,n,kind,shift=False):
    rng=np.random.default_rng(seed);metrics=np.zeros((len(models),5));num=40
    for _ in range(num):
        e=topology(rng,n,kind);x=rng.uniform(-.85,.85,n);choices=actions(n)
        a=choices[int(rng.integers(len(choices)))];y=law.step(x,a,e,shift)
        # Counterfactual effect uses the same state with a different intervention.
        b=choices[int(rng.integers(len(choices)))];yb=law.step(x,b,e,shift)
        # Ground truth selects a feasible target, not a label provided to learners.
        target=law.step(x,choices[int(rng.integers(len(choices)))],e,shift)
        plan_x=x.copy();pred=[x.copy() for m in models]
        for h in range(12):
            act=choices[int(rng.integers(len(choices)))];plan_x=law.step(plan_x,act,e,shift)
            for i,m in enumerate(models):pred[i]=m.predict(pred[i],act,e)
        for i,m in enumerate(models):
            yp=m.predict(x,a,e);bp=m.predict(x,b,e)
            best=min(choices,key=lambda v:np.mean((m.predict(x,v,e)-target)**2))
            metrics[i]+=[np.mean((yp-y)**2),np.mean(((bp-yp)-(yb-y))**2),np.mean((pred[i]-plan_x)**2),np.mean((law.step(x,best,e,shift)-target)**2),float(np.array_equal(law.step(x,best,e,shift),target))]
    return metrics/num

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();records=[];names=['typed-rls','linear-rls','untyped-rls','typed-sgd']
    for seed in range(12):
        law=Law(np.random.default_rng(SEED+seed));
        for active in (False,True):
            models,curve=train(law,SEED+1000+seed,active)
            for n,kind,shift in [(8,0,False),(8,1,False),(8,2,False),(32,2,False),(128,2,False),(32,2,True)]:
                scores=evaluate(law,models,SEED+9000+seed,n,kind,shift)
                for m,name,score in zip(models,names,scores):
                    records.append(dict(seed=seed,active=active,model=name,n=n,kind=kind,shift=shift,observations=m.n,bytes=m.size(),mse=score[0],counterfactual_mse=score[1],rollout_mse=score[2],planning_mse=score[3],exact_action_effect=score[4]))
            if seed==0:emit(event='learning_curve',active=active,first=curve[:4],last=curve[-4:])
    with (OUT/'records.json').open('x') as f:json.dump(records,f,indent=2)
    for active in (False,True):
        for n,kind,shift in [(8,0,False),(8,1,False),(8,2,False),(32,2,False),(128,2,False),(32,2,True)]:
            for name in names:
                a=[r for r in records if (r['active'],r['n'],r['kind'],r['shift'],r['model'])==(active,n,kind,shift,name)]
                emit(event='aggregate',active=active,n=n,kind=kind,shift=shift,model=name,bytes=a[0]['bytes'],observations=a[0]['observations'],seeds=len(a),**{k:float(np.mean([r[k] for r in a])) for k in ('mse','counterfactual_mse','rollout_mse','planning_mse','exact_action_effect')})
    emit(event='completed',records=len(records),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
