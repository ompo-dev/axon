"""Bounded structural repair from inherited motifs, on a new prospective reserve.

All arms receive 64 fit and 32 validation observations from [-1,1]. Test
inputs are independent draws from [-2,2]. Repair never uses the test labels.
"""
import importlib.util
import itertools
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('inheritance',Path(__file__).with_name('audit-m1-hypothesis-inheritance.py'))
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);m=h.m
OUT=Path('.axon-memory/m1-hypothesis-repair-20261214')
SEED=20261214

def subtrees(e):
    yield e
    if isinstance(e,tuple):
        for v in e[1:]:yield from subtrees(v)

def grow_library(patterns):
    old={e for p in patterns for v in p for e in subtrees(v)}|set(range(4))
    small=sorted((e for e in old if m.size(e)<=3),key=repr)
    new=set(old)
    for e in old:
        if m.size(e)<7:new.update((op,e) for op in m.UNARY)
        for v in small:
            if m.size(e)+m.size(v)+1<=7:
                a,b=sorted((e,v),key=repr);new.update((op,a,b) for op in m.BINARY)
    # Numerical dedup on independent input probes, prefer simpler expressions.
    probe=np.random.default_rng(SEED+81000).uniform(-2,2,(128,4));cache={};seen=set();out=[]
    for e in sorted(new,key=lambda e:(m.size(e),repr(e))):
        v=m.evaluate(e,probe,cache);v=v-v.mean();norm=np.linalg.norm(v)
        if norm<1e-9:continue
        v=v/norm;v*=1 if v[np.argmax(abs(v))]>0 else -1;key=np.round(v,7).tobytes()
        if key not in seen:seen.add(key);out.append(e)
    return out

def fit_model(expr,x,y,v,z):
    a=m.matrix(expr,x);b=m.matrix(expr,v);w=np.linalg.lstsq(a,y,rcond=1e-8)[0]
    error=float(np.mean((b@w-z)**2));return tuple(expr),w,error,1+sum(m.size(e)+1 for e in expr)

def score(model,variance):return model[2]/variance+.00002*model[3]

def repair(engine,lib,x,y,v,z):
    variance=max(np.var(z),1e-12);weights,train_err=engine.fit(x,y);pred=np.einsum('hnd,hd->hn',engine.design(v),weights);val=np.mean((pred-z)**2,axis=1)
    rank=val/variance+.00002*engine.cost;ids=np.argsort(rank)[:12]
    initial=engine.choose(x,y,v,z);best=initial;front=[tuple(engine.patterns[k]) for k in ids];visited=set(front);a=m.matrix(lib,x)[:,1:];b=m.matrix(lib,v)[:,1:]
    costs=np.array([m.size(e) for e in lib]);tested=0
    for generation in range(3):
        candidates=[]
        for p in front:
            # Replace a component or add one; all other coefficients refitted.
            subsets={p}|{p[:j]+p[j+1:] for j in range(len(p))}
            for base in subsets:
                if len(base)>=7:continue
                ax=m.matrix(base,x);vx=m.matrix(base,v);q,_=np.linalg.qr(ax,mode='reduced');res=y-q@(q.T@y);proj=a-q@(q.T@a);norm=(proj*proj).sum(0)
                corr=proj.T@res;gain=(corr*corr/norm.clip(1e-10))/(1+.025*costs);gain[norm<1e-9]=-1
                # Both training and validation support proposals, but no outer
                # test labels. Score all one-term linear updates by residualized
                # predictions without refitting thousands of small systems.
                base_w=np.linalg.lstsq(ax,y,rcond=1e-8)[0];projection=np.linalg.lstsq(ax,a,rcond=1e-8)[0];coef=corr/norm.clip(1e-10)
                base_pred=vx@base_w;vproj=b-vx@projection;errs=np.mean((base_pred[:,None]+vproj*coef-z[:,None])**2,axis=0);rank2=errs/variance+.00002*costs;rank2[norm<1e-9]=np.inf
                for j in set(np.argsort(-gain)[:6])|set(np.argsort(rank2)[:10]):
                    e=lib[j]
                    if norm[j]<1e-9 or e in base:continue
                    p2=tuple(sorted((*base,e),key=repr))
                    if p2 in visited:continue
                    visited.add(p2);tested+=1;model=fit_model(p2,x,y,v,z);candidates.append(model)
        if not candidates:break
        candidates.sort(key=lambda r:score(r,variance));front=[r[0] for r in candidates[:8]]
        if score(candidates[0],variance)<score(best,variance):best=candidates[0]
        if best[2]<.00004:break
    return best,initial,tested

def law(x,family,p,w):
    if family<7:return m.law(x,family,p,w)
    a,b,c,d=x[:,p].T
    if family==7:f=np.cos(a*b)*c;g=np.sin(c+d)
    elif family==8:f=np.tanh(a+b)*d;g=np.cos(c*d)
    else:f=np.exp(.6*a*b);g=np.where(c>0,d,-d)
    return w[0]+w[1]*a+w[2]*f+w[3]*g

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();patterns,_=h.inherited();engine=h.Hypotheses(patterns);lib=grow_library(patterns)
    m.emit(event='library',patterns=len(patterns),grown_terms=len(lib),max_cost=max(map(m.size,lib)))
    records=[]
    # Families 7/8 were not present in the previous campaign, 5 was a known
    # failure mode. 6/9 contain primitives not in the grammar. No test tuning.
    families=(0,1,2,3,4,5,7,8,6,9)
    for i in range(60):
        r=np.random.default_rng(SEED+83000+i);family=families[i%len(families)];p=r.permutation(4);w=r.uniform(.5,1.5,4)*r.choice([-1,1],4)
        x=r.uniform(-1,1,(64,4));y=law(x,family,p,w)+r.normal(0,.005,64);v=r.uniform(-1,1,(32,4));z=law(v,family,p,w)+r.normal(0,.005,32);test=r.uniform(-2,2,(512,4));actual=law(test,family,p,w)
        prior=engine.choose(x,y,v,z);trigger=prior[2]>.00008
        if trigger:fixed,_,tested=repair(engine,lib,x,y,v,z)
        else:fixed=prior;tested=0
        # A fixed threshold based on the noise variance, not OOD test labels.
        # Abstention is a warning about inadequate observed fit, not a proof.
        for name,model in [('inherited',prior),('repair',fixed),('expanded-search',m.fit_sparse(lib,x,y,v,z))]:
            err=float(np.mean((m.predict(model,test)-actual)**2));records.append(dict(seed=i,family=family,method=name,mse=err,validation=model[2],accepted=bool(model[2]<=.00008),complexity=model[3],expression=[repr(e) for e in model[0]],trigger=trigger,tested=tested if name=='repair' else 0))
        if i%10==0:m.emit(event='progress',i=i,seconds=time.perf_counter()-start)
    with (OUT/'records.json').open('x') as f:json.dump(records,f,indent=2)
    for group in ('seen','new','outside'):
        for name in ('inherited','repair','expanded-search'):
            a=[r for r in records if r['method']==name and ('seen' if r['family']<5 else 'new' if r['family'] in (5,7,8) else 'outside')==group];e=np.array([r['mse'] for r in a]);accepted=[r for r in a if r['accepted']]
            m.emit(event='aggregate',group=group,method=name,n=len(a),median_mse=float(np.median(e)),below_001=int((e<.001).sum()),accepted=len(accepted),false_confidence=sum(r['mse']>=.001 for r in accepted),mean_tested=float(np.mean([r['tested'] for r in a])))
    m.emit(event='completed',records=len(records),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
