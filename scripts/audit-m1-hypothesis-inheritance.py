"""Inherit structural hypotheses, then actively discriminate competing laws.

Source equations are selected from the previous recorded experiment. No source
coefficient, simulator family ID, or target label is inherited. Compare fixed
random acquisition against uncertainty-directed acquisition at equal budgets.
"""
import ast
import importlib.util
import itertools
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('law',Path(__file__).with_name('audit-m1-law-induction.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=Path('.axon-memory/m1-hypothesis-inheritance-20261214')
SEED=20261214

def remap(e,p):
    if isinstance(e,int):return p[e]
    args=[remap(v,p) for v in e[1:]]
    if e[0] in m.BINARY:args.sort(key=repr)
    return (e[0],*args)

def simplify(e,x,y,v,z):
    # Fit all subsets of the already discovered <=8 terms. Simplicity wins
    # only when independent validation supports it.
    a=m.matrix(e,x);b=m.matrix(e,v);best=None
    for bits in range(1<<len(e)):
        idx=[i for i in range(len(e)) if bits>>i&1];ids=[0]+[i+1 for i in idx]
        w=np.linalg.lstsq(a[:,ids],y,rcond=1e-9)[0];error=np.mean((b[:,ids]@w-z)**2)
        score=error/max(np.var(y),1e-12)+.000003*(1+sum(m.size(e[i])+1 for i in idx))
        if best is None or score<best[0]:best=(score,tuple(e[i] for i in idx),float(error))
    return best[1:]

def inherited():
    rec=json.loads((m.OUT/'records.json').read_text());patterns=set();source=[]
    for i,row in enumerate(rec['source']):
        r=np.random.default_rng(SEED+1000+i);f=i%5;p=r.permutation(4);w=r.uniform(.5,1.5,4)*r.choice([-1,1],4)
        x,y=m.sample(r,256,1.,f,p,w,.001);v,z=m.sample(r,128,1.2,f,p,w,.001)
        e,error=simplify([ast.literal_eval(v) for v in row['expressions']],x,y,v,z)
        source.append(dict(terms=[repr(v) for v in e],validation=error))
        # Variable renaming symmetry; do not inherit sensor identity either.
        for p in itertools.permutations(range(4)):patterns.add(tuple(sorted(set(remap(v,p) for v in e),key=repr)))
    return sorted(patterns,key=repr),source

class Hypotheses:
    def __init__(self,patterns):
        self.patterns=patterns;self.terms=sorted({v for p in patterns for v in p},key=repr);index={v:i+1 for i,v in enumerate(self.terms)}
        self.width=max(map(len,patterns))+1;self.ids=np.zeros((len(patterns),self.width),int);self.mask=np.zeros_like(self.ids,bool)
        for i,p in enumerate(patterns):
            ids=[0]+[index[e] for e in p];self.ids[i,:len(ids)]=ids;self.mask[i,:len(ids)]=True
        self.cost=np.array([1+sum(m.size(e)+1 for e in p) for p in patterns]);self.params=self.mask.sum(1)
    def design(self,x):return m.matrix(self.terms,x)[:,self.ids].transpose(1,0,2)*self.mask[:,None,:]
    def fit(self,x,y):
        a=self.design(x);ata=a.transpose(0,2,1)@a;aty=a.transpose(0,2,1)@y
        # Weak ridge to prevent near-collinear structures from exploding.
        w=np.linalg.solve(ata+1e-6*np.eye(self.width),aty[...,None])[...,0]
        residual=np.mean((np.einsum('hnd,hd->hn',a,w)-y)**2,axis=1)
        return w,residual
    def choose(self,x,y,v,z):
        w,err=self.fit(x,y);val=np.mean((np.einsum('hnd,hd->hn',self.design(v),w)-z)**2,axis=1)
        score=val/max(np.var(z),1e-12)+.00002*self.cost
        k=int(score.argmin());return self.patterns[k],w[k,:self.params[k]],float(val[k]),int(self.cost[k])
    def next_probe(self,x,y,pool):
        w,err=self.fit(x,y)
        # BIC-style ranking from current observations only, no hidden labels.
        rank=np.log(err+2.5e-5)+self.params*np.log(len(x))/len(x)+.002*self.cost
        ids=np.argsort(rank)[:min(16,len(rank))];cache={};a=m.matrix(self.terms,pool)
        p=(a[:,self.ids[ids]].transpose(1,0,2)*self.mask[ids,None,:]);p=np.einsum('hnd,hd->hn',p,w[ids]);
        # Prefer experiments on which the plausible laws disagree, penalize
        # near-duplicates. Query pool is in the allowed range, not test range.
        distance=np.min(np.sum((pool[:,None,:]-x[None,:,:])**2,axis=-1),axis=1)
        return pool[int(np.argmax(np.var(p,axis=0)*np.minimum(distance,1.))) ]

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();patterns,source=inherited();h=Hypotheses(patterns)
    m.emit(event='heritage',source_worlds=len(source),patterns=len(patterns),unique_terms=len(h.terms),median_source_mse=float(np.median([v['validation'] for v in source])))
    lib=m.library(np.random.default_rng(SEED).uniform(-1.8,1.8,(96,4)))
    r=np.random.default_rng(SEED+72000);random_patterns=[tuple(sorted([lib[i] for i in r.choice(len(lib),len(p),replace=False)],key=repr)) for p in patterns];random_h=Hypotheses(random_patterns)
    rows=[]
    for i in range(70):
        r=np.random.default_rng(SEED+73000+i);family=i%7;p=r.permutation(4);w=r.uniform(.5,1.5,4)*r.choice([-1,1],4)
        # All arms see the same initial observations, validation and test.
        initial,y0=m.sample(r,8,1.,family,p,w,.005);extra,yextra=m.sample(r,24,1.,family,p,w,.005);v,z=m.sample(r,32,1.,family,p,w,.005);test,actual=m.sample(r,512,2.,family,p,w,0.)
        pools=r.uniform(-1.,1.,(24,96,4));noise=r.normal(0,.005,24)
        x=np.vstack([initial,extra]);y=np.r_[y0,yextra]
        xa=initial.copy();ya=y0.copy()
        for j,pool in enumerate(pools):
            q=h.next_probe(xa,ya,pool);xa=np.vstack([xa,q]);ya=np.r_[ya,m.law(q[None,:],family,p,w)[0]+noise[j]]
        for name,engine,xx,yy in [('inherited-random',h,x,y),('inherited-active',h,xa,ya),('random-structures',random_h,x,y)]:
            model=engine.choose(xx,yy,v,z);pred=m.predict(model,test);rows.append(dict(seed=i,family=family,method=name,mse=float(np.mean((pred-actual)**2)),validation=model[2],complexity=model[3],expression=[repr(e) for e in model[0]],weights=model[1].tolist()))
        model=m.fit_sparse(lib,x,y,v,z);rows.append(dict(seed=i,family=family,method='full-search',mse=float(np.mean((m.predict(model,test)-actual)**2)),validation=model[2],complexity=model[3],expression=[repr(e) for e in model[0]]))
        pred,_=m.ridge(x,y,v,z,test);rows.append(dict(seed=i,family=family,method='polynomial',mse=float(np.mean((pred-actual)**2))))
    with (OUT/'records.json').open('x') as f:json.dump(dict(source=source,patterns=[[repr(e) for e in p] for p in patterns],records=rows),f,indent=2)
    for family in ('seen-compositions','unseen-composition','outside-grammar'):
        for name in ('inherited-random','inherited-active','random-structures','full-search','polynomial'):
            a=[r for r in rows if r['method']==name and ('seen-compositions' if r['family']<5 else 'unseen-composition' if r['family']==5 else 'outside-grammar')==family];err=np.array([v['mse'] for v in a]);m.emit(event='aggregate',family=family,method=name,n=len(a),median_mse=float(np.median(err)),mean_mse=float(err.mean()),below_001=int((err<.001).sum()),below_01=int((err<.01).sum()))
    m.emit(event='completed',seconds=time.perf_counter()-start,records=len(rows))

if __name__=='__main__':main()
