"""Streaming sensory assemblies from sparse pair coactivation statistics.

No replay of raw observations for learning. Fixed channel cap and local
conditional thresholds are inductive biases, not hidden motif labels.
"""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('factor',Path(__file__).with_name('audit-m1-event-factorization.py'))
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f);m=f.m
OUT=Path('.axon-memory/m1-sparse-morphogenesis-20261214')

class Tissue:
    def __init__(self,d):
        self.d=d;self.count=np.zeros(d,np.uint16);self.edges=[{} for _ in range(d)];self.events=0;self.work=0
    def observe(self,x):
        ids=np.flatnonzero(x).tolist();self.events+=1
        for i in ids:
            self.count[i]+=1
            for j in ids:
                if i==j:continue
                self.edges[i][j]=self.edges[i].get(j,0)+1;self.work+=1
    def develop(self,threshold=.70):
        candidates=[]
        for i,edges in enumerate(self.edges):
            n=int(self.count[i]);
            if n<5:continue
            selected=[j for j,v in edges.items() if v/n>=threshold and v>=4];selected.append(i)
            if len(selected)<4:continue
            x=np.zeros(self.d,bool);x[selected]=True;candidates.append((n,x))
        # Group mutually similar anchors, then use a majority of their fields.
        groups=[]
        for n,x in sorted(candidates,key=lambda v:-v[0]):
            best=-1;score=.58
            for i,g in enumerate(groups):
                s=m.f1(x,np.mean(g,axis=0)>=.5)
                if s>score:best=i;score=s
            if best<0:groups.append([x])
            else:groups[best].append(x)
        p=[np.mean(g,axis=0)>=.5 for g in groups];p=[x for x in p if x.sum()>=4]
        return np.array(p[:64],bool).reshape(-1,self.d)
    def state_bytes(self):return self.count.nbytes+4*sum(len(e) for e in self.edges)

def run(seed,threshold,baseline=False):
    rng=np.random.default_rng(m.SEED+seed);w=m.World(rng,n=24,d=192);t=Tissue(w.d);events=[]
    start=time.perf_counter()
    for _ in range(240):
        before=set(rng.choice(w.n,int(rng.integers(0,4)),replace=False).tolist());changed=set(rng.choice(w.n,int(rng.integers(2,4)),replace=False).tolist());after=before^changed
        a=w.scene(before,.004);b=w.scene(after,.004)
        for d in (b&~a,a&~b):
            if d.sum()>=4:t.observe(d);events.append(d)
    p=t.develop(threshold);elapsed=time.perf_counter()-start;models={'sparse':p};batch_time=None
    if baseline:
        now=time.perf_counter();models['batch']=f.grow(events)[0];batch_time=time.perf_counter()-now
    results={}
    for name,q in models.items():
        coverage=[max((m.f1(a,b) for b in q),default=0.) for a in w.motifs];results[name]=dict(concepts=len(q),perfect=sum(v==1 for v in coverage),coverage=float(np.mean(coverage)),packed_bytes=len(q)*24,exact=0,f1=0.)
    n=0
    for k in (3,7):
        for noisy in (False,True):
            for _ in range(48):
                changed=set(rng.choice(w.n,2,replace=False).tolist());others=[v for v in range(w.n) if v not in changed];a=set(rng.choice(others,2,replace=False).tolist());c=set(rng.choice(others,k,replace=False).tolist());initial=set(j for j in changed if rng.random()<.5);a|=initial;c|=initial;b=a^changed;d=c^changed
                noise=.008 if noisy else 0.;x,y,z=[w.scene(v,noise) for v in (a,b,c)];target=w.scene(d);n+=1
                for name,q in models.items():
                    est=m.analogy(x,y,z,q);results[name]['exact']+=int(np.array_equal(est,target));results[name]['f1']+=m.f1(est,target)
    for r in results.values():r['f1']/=n
    return dict(seed=seed,threshold=threshold,n=n,events=t.events,state_bytes=t.state_bytes(),updates=t.work,sparse_seconds=elapsed,batch_seconds=batch_time,results=results)

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();dev=[]
    for threshold in (.55,.65,.75,.85):
        a=[run(s+61000,threshold) for s in range(4)];dev+=a;m.emit(event='selection',threshold=threshold,exact=sum(r['results']['sparse']['exact'] for r in a),n=sum(r['n'] for r in a))
    threshold=max((.55,.65,.75,.85),key=lambda v:sum(r['results']['sparse']['exact'] for r in dev if r['threshold']==v));rows=[]
    for s in range(12):
        row=run(s+62000,threshold,baseline=True);rows.append(row);m.emit(event='world',**row)
    with (OUT/'records.json').open('x') as f:json.dump(dict(selection=dev,test=rows),f,indent=2)
    for name in ('sparse','batch'):
        a=[r['results'][name] for r in rows];m.emit(event='test',method=name,n=sum(r['n'] for r in rows),exact=sum(r['exact'] for r in a),**{k:float(np.mean([r[k] for r in a])) for k in ('concepts','perfect','coverage','packed_bytes','f1')})
    m.emit(event='completed',threshold=threshold,mean_state_bytes=float(np.mean([r['state_bytes'] for r in rows])),sparse_seconds=sum(r['sparse_seconds'] for r in rows),batch_seconds=sum(r['batch_seconds'] for r in rows),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
