"""Discover local Boolean transition functions and dependencies from experience.

The simulator uses multiple kinds of action. The learner is not given action
IDs, concept IDs, which concepts change or the true transition functions.
The local two-input Boolean grammar is an explicit inductive bias.
"""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('ground',Path(__file__).with_name('audit-m1-grounded-concept-dynamics.py'))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g);m=g.m
OUT=Path('.axon-memory/m1-discovered-transition-rules-20261214')

def private_action(ids,rule):
    before=set(ids);after=set(ids)
    for target,source,op in rule:
        a=target in before;b=source in before
        value=(not a,True,False,b,a and b,a or b,a!=b)[op]
        if value:after.add(target)
        else:after.discard(target)
    return after

def cue_index(keys,cue):
    scores=(keys&cue).sum(1)/np.maximum(1,(keys|cue).sum(1));j=int(scores.argmax());return j if scores[j]>=.4 else -1

class Rules:
    def __init__(self,n):self.n=n;self.keys=None;self.tables=[]
    def fit(self,keys,training,validation):
        self.keys=keys;n=self.n
        for j in range(len(keys)):
            fit=[(a,b) for k,a,b in training if k==j];val=[(a,b) for k,a,b in validation if k==j];rules=[]
            if len(fit)<8 or not val:self.tables.append(rules);continue
            x,y=map(np.array,zip(*fit));vx,vy=map(np.array,zip(*val))
            for target in range(n):
                default=(vx[:,target]!=vy[:,target]).sum();best=(float(default),0,0,10)
                # Every receiving concept may choose one source concept and
                # any of the 16 Boolean truth tables. 0b1100 is self identity
                # when the index is 2*self + source (bits little-endian).
                a=x[:,target,None].astype(np.uint8)*2+x.astype(np.uint8);b=vx[:,target,None].astype(np.uint8)*2+vx.astype(np.uint8)
                for source in range(n):
                    seen=np.bincount(a[:,source],minlength=4);pos=np.bincount(a[:,source],weights=y[:,target],minlength=4);table=0
                    for k in range(4):
                        # Unseen situations retain the old target by default.
                        yes=pos[k]*2>seen[k] if seen[k] else k>=2
                        table|=int(yes)<<k
                    pred=(table>>b[:,source])&1;err=int((pred!=vy[:,target]).sum());cost=1 if table in (0,15,3) else 2 if table in (5,10) else 3
                    score=err+.35*cost
                    if score<best[0]:best=(score,cost,source,table)
                if best[1]:rules.append((target,best[2],best[3]))
            self.tables.append(rules)
    def apply(self,state,cue):
        j=cue_index(self.keys,cue);out=state.copy()
        if j>=0:
            for target,source,table in self.tables[j]:out[target]=bool((table>>(2*int(state[target])+int(state[source])))&1)
        return out

def run(seed):
    rng=np.random.default_rng(m.SEED+seed);a=m.World(rng);b=m.World(rng);cues=np.zeros((12,64),bool);laws=[]
    for j,c in enumerate(cues):
        c[rng.choice(64,10,replace=False)]=True;targets=rng.choice(24,2,replace=False);laws.append([(int(t),int(rng.choice([i for i in range(24) if i!=t])),(2*j+k)%7) for k,t in enumerate(targets)])
    p=m.Tissue(a.d);q=m.Tissue(b.d)
    for _ in range(240):
        x,y=a.pair(int(rng.integers(0,3)),.004);p.observe(x,y);x,y=b.pair(int(rng.integers(0,3)),.004);q.observe(x,y)
    p=p.consolidate();q=q.consolidate();pairs=[]
    for _ in range(192):
        ids=rng.choice(24,int(rng.integers(3,5)),replace=False).tolist();pairs.append((a.scene(ids,.004),b.scene(ids,.004)))
    links,_=g.bind(p,q,pairs);cue_tissue=m.Tissue(64,gate=.45,cap=32);training=[];validation=[];xor=g.Dynamics(len(p));n=0
    # Identical observations for both learners. Separately held observations
    # choose which local dependencies to retain. No test label reaches fit.
    for t in range(1200):
        j=int(rng.integers(12));ids=set(rng.choice(24,int(rng.integers(1,9)),replace=False).tolist());x=a.scene(ids,.004);y=a.scene(private_action(ids,laws[j]),.004);cue=cues[j]^(rng.random(64)<.004);u=g.active(x,p);v=g.active(y,p)
        if t<960:cue_tissue.event(cue);xor.observe(cue,u,v);training.append((cue,u,v))
        else:validation.append((cue,u,v))
    keys=cue_tissue.consolidate();xor.consolidate();model=Rules(len(p));encode=lambda rows:[(cue_index(keys,c),x,y) for c,x,y in rows];model.fit(keys,encode(training),encode(validation));records=[]
    for horizon in (1,3,5):
        for _ in range(96):
            ids=set(rng.choice(24,int(rng.integers(9,13)),replace=False).tolist());x=a.scene(ids,.008);z=g.active(x,p);base=z.copy();target=ids.copy()
            for j in rng.choice(12,horizon,replace=True):
                cue=cues[j]^(rng.random(64)<.008);target=private_action(target,laws[j]);z=model.apply(z,cue);base=xor.apply(base,cue)
            y=b.scene(target)
            for name,state in [('rules',z),('xor',base),('no-action',g.active(x,p))]:
                estimate=g.transfer(state,q,links,b.d);records.append(dict(seed=seed,horizon=horizon,method=name,exact=bool(np.array_equal(estimate,y)),f1=m.f1(estimate,y)))
    return dict(seed=seed,cues=len(keys),rules=sum(len(v) for v in model.tables),rule_bytes=sum(len(v)*3 for v in model.tables),concept_bytes=(len(p)+len(q))*24+len(links)+len(keys)*8),records

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();worlds=[];rows=[]
    for i in range(12):
        w,r=run(92000+i);worlds.append(w);rows+=r;m.emit(event='world',**w)
    with (OUT/'records.json').open('x') as f:json.dump(dict(worlds=worlds,records=rows),f,separators=(',',':'))
    m.emit(event='growth',**{k:float(np.mean([r[k] for r in worlds])) for k in worlds[0] if k!='seed'})
    for h in (1,3,5):
        for name in ('rules','xor','no-action'):
            a=[r for r in rows if r['horizon']==h and r['method']==name];m.emit(event='test',horizon=h,method=name,n=len(a),exact=sum(r['exact'] for r in a),f1=float(np.mean([r['f1'] for r in a])))
    m.emit(event='completed',records=len(rows),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
