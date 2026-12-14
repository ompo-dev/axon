"""Induce executable expressions from observations; inherit discovered motifs.

No true equation or coefficients reach the learner. Primitive grammar and
resource limits are supplied. Synthetic tests include out-of-grammar laws.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import itertools
import json
import time
from pathlib import Path
import numpy as np

OUT=Path('.axon-memory/m1-law-induction-20261214')
SEED=20261214
UNARY=('sin','cos','tanh','softsign','square')
BINARY=('add','mul')

def emit(**kw):print(json.dumps(kw),flush=True)
def size(e):return 1+sum(size(v) for v in e[1:]) if isinstance(e,tuple) else 1
def evaluate(e,x,cache):
    if e in cache:return cache[e]
    if isinstance(e,int):v=x[:,e]
    else:
        op=e[0];a=evaluate(e[1],x,cache)
        if op=='sin':v=np.sin(a)
        elif op=='cos':v=np.cos(a)
        elif op=='tanh':v=np.tanh(a)
        elif op=='softsign':v=a/(1+abs(a))
        elif op=='square':v=a*a
        elif op=='add':v=a+evaluate(e[2],x,cache)
        elif op=='mul':v=a*evaluate(e[2],x,cache)
        else:raise ValueError(op)
    cache[e]=v;return v

def library(probes,max_cost=5):
    # Deduplicate functions up to sign/affine scaling on independent probes.
    # These probes never contain task observations or targets.
    groups={1:list(range(probes.shape[1]))};seen=set();cache={}
    def keep(e):
        v=evaluate(e,probes,cache);v=v-v.mean();norm=np.linalg.norm(v)
        if norm<1e-9:return False
        v=v/norm;v*=1 if v[np.argmax(abs(v))]>0 else -1
        key=np.round(v,7).tobytes()
        if key in seen:return False
        seen.add(key);return True
    for e in groups[1]:keep(e)
    for cost in range(2,max_cost+1):
        candidates=[(op,e) for op in UNARY for e in groups[cost-1]]
        for a in range(1,cost-1):
            b=cost-1-a
            if a>b:continue
            for l in groups[a]:
                for r in groups[b]:
                    if a==b and repr(l)>repr(r):continue
                    candidates.extend((op,l,r) for op in BINARY)
        groups[cost]=[e for e in candidates if keep(e)]
    return [e for k in groups for e in groups[k]]

def matrix(expr,x):
    cache={};return np.column_stack([np.ones(len(x))]+[evaluate(e,x,cache) for e in expr])

def fit_sparse(expr,x,y,v,z,max_terms=8):
    a=matrix(expr,x);b=matrix(expr,v);mean=a[:,1:].mean(0);center=a[:,1:]-mean
    scale=np.linalg.norm(center,axis=0).clip(1e-10);c=center/scale
    costs=np.array([size(e) for e in expr]);chosen=[];basis=np.empty((len(x),0));res=y-y.mean();best=None
    variance=max(np.var(y),1e-12)
    for step in range(max_terms+1):
        ids=[0]+[i+1 for i in chosen];w=np.linalg.lstsq(a[:,ids],y,rcond=1e-9)[0]
        error=float(np.mean((b[:,ids]@w-z)**2));complexity=1+sum(costs[i]+1 for i in chosen)
        # MDL-inspired finite sample penalty. Not a universal code-length bound.
        score=error/variance+0.000015*complexity
        if best is None or score<best[0]:best=(score,[expr[i] for i in chosen],w,error,int(complexity))
        if step==max_terms:break
        projected=c-basis@(basis.T@c) if basis.shape[1] else c
        norm=np.linalg.norm(projected,axis=0);gain=abs(projected.T@res)/norm.clip(1e-10)/(1+.025*(costs-1))
        gain[norm<1e-7]=-1;gain[chosen]=-1
        j=int(np.argmax(gain));
        if gain[j]<1e-9:break
        q=projected[:,j]/norm[j];basis=np.column_stack([basis,q]);res-=q*(q@res);chosen.append(j)
    return best[1:]

def predict(model,x):return matrix(model[0],x)@model[1]
def ridge(x,y,v,z,xt):
    # Select regularization on the same validation observations.
    powers=[p for p in itertools.product(range(4),repeat=4) if 0<sum(p)<=3]
    def features(x):return np.column_stack([np.ones(len(x))]+[np.prod(x**p,axis=1) for p in powers])
    a,b=features(x),features(v);best=None
    for lam in (1e-6,1e-3,.01,.1,1.):
        w=np.linalg.solve(a.T@a+lam*np.eye(a.shape[1]),a.T@y);loss=np.mean((b@w-z)**2)
        if best is None or loss<best[0]:best=(loss,w)
    return features(xt)@best[1],a.shape[1]*8

def law(x,family,perm,w):
    a,b,c,d=x[:,perm].T
    # Private simulator independent of the expression evaluator.
    if family==0:f=np.sin(a*b);h=np.tanh(c+d)
    elif family==1:f=np.cos(a+b);h=c*np.tanh(d)
    elif family==2:f=np.tanh(a*b);h=(c+d)/(1+abs(c+d))
    elif family==3:f=a*np.sin(b);h=np.cos(c*d)
    elif family==4:f=(a*b)/(1+abs(a*b));h=c*c*d
    elif family==5:f=np.sin(a+b)*c;h=np.tanh(c*d)
    elif family==6:f=np.exp(.6*a*b);h=np.where(c>0,d,-d)
    else:raise ValueError(family)
    return w[0]+w[1]*a+w[2]*f+w[3]*h

def sample(rng,n,range_,family,perm,w,noise):
    x=rng.uniform(-range_,range_,(n,4));y=law(x,family,perm,w);return x,y+rng.normal(0,noise,n)

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();rng=np.random.default_rng(SEED)
    lib=library(rng.uniform(-1.8,1.8,(96,4)));flat=[e for e in lib if size(e)<=2]
    emit(event='library',candidates=len(lib),flat=len(flat),grammar=UNARY+BINARY)
    inherited=set();source=[]
    # Different source worlds with permuted sensors. Only selected expressions
    # are inherited; no source coefficients or raw data cross the boundary.
    for i in range(24):
        r=np.random.default_rng(SEED+1000+i);family=i%5;perm=r.permutation(4);w=r.uniform(.5,1.5,4)*r.choice([-1,1],4)
        x,y=sample(r,256,1.,family,perm,w,.001);v,z=sample(r,128,1.2,family,perm,w,.001)
        m=fit_sparse(lib,x,y,v,z);inherited.update(m[0]);source.append(dict(family=family,expressions=[repr(e) for e in m[0]],validation=m[2]))
    memory=sorted(inherited,key=repr);emit(event='heritage',source_worlds=len(source),motifs=len(memory),source_median_mse=float(np.median([v['validation'] for v in source])))
    records=[]
    for i in range(56):
        r=np.random.default_rng(SEED+9000+i);family=i%7;perm=r.permutation(4);w=r.uniform(.5,1.5,4)*r.choice([-1,1],4)
        x,y=sample(r,32,.8,family,perm,w,.005);v,z=sample(r,32,1.,family,perm,w,.005);test,actual=sample(r,256,2.,family,perm,w,0.)
        random=[lib[j] for j in r.choice(len(lib),len(memory),replace=False)]
        for name,expr in [('flat',flat),('full-search',lib),('random-matched',random),('inherited',memory)]:
            now=time.perf_counter();m=fit_sparse(expr,x,y,v,z);pred=predict(m,test)
            records.append(dict(seed=i,family=family,method=name,mse=float(np.mean((pred-actual)**2)),validation=m[2],complexity=m[3],coefficients=len(m[1]),candidates=len(expr),seconds=time.perf_counter()-now,expression=[repr(e) for e in m[0]],weights=m[1].tolist()))
        pred,bytes_=ridge(x,y,v,z,test);records.append(dict(seed=i,family=family,method='polynomial',mse=float(np.mean((pred-actual)**2)),bytes=bytes_))
    with (OUT/'records.json').open('x') as f:json.dump(dict(source=source,records=records,heritage=[repr(e) for e in memory]),f,indent=2)
    for family in ('seen-compositions','unseen-composition','outside-grammar'):
        for name in ('flat','full-search','random-matched','inherited','polynomial'):
            a=[r for r in records if r['method']==name and ('seen-compositions' if r['family']<5 else 'unseen-composition' if r['family']==5 else 'outside-grammar')==family]
            err=np.array([v['mse'] for v in a]);emit(event='aggregate',family=family,method=name,n=len(a),median_mse=float(np.median(err)),mean_mse=float(err.mean()),below_001=int((err<.001).sum()),below_01=int((err<.01).sum()))
    emit(event='completed',seconds=time.perf_counter()-start,records=len(records))

if __name__=='__main__':main()
