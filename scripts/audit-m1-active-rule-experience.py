"""Choose informative state interventions before observing their outcomes.

Prospective concept-boundary experiment; known latent interface, unknown
transition functions. Random and active policies share the same candidate
pool and validation budget. Balanced-state arm has a different sampling prior.
"""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('online',Path(__file__).with_name('audit-m1-online-concept-rules.py'))
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o);m=o.m;r=o.r
OUT=Path('.axon-memory/m1-active-rule-experience-20261214')
N=24

def vec(ids):return np.array([j in ids for j in range(N)],bool)
def sample(rng,lo,hi):return vec(set(rng.choice(N,int(rng.integers(lo,hi+1)),replace=False).tolist()))
def outcome(x,law):return vec(r.private_action(set(np.flatnonzero(x)),law))

def choose(model,j,pool):
    if j not in model.stats:return pool[0]
    counts=model.stats[j].sum(-1);idx=2*pool[:,:,None].astype(np.uint8)+pool[:,None,:].astype(np.uint8)
    # Maximize coverage of rarely observed joint input configurations.
    values=counts[np.arange(N)[None,:,None],np.arange(N)[None,None,:],idx]
    scores=(1/(1+values.astype(float))).sum((1,2));return pool[int(scores.argmax())]

def run(seed):
    rng=np.random.default_rng(m.SEED+seed);keys=np.eye(12,dtype=bool);laws=[]
    for j in range(12):
        targets=rng.choice(N,2,replace=False);laws.append([(int(t),int(rng.choice([i for i in range(N) if i!=t])),(2*j+k)%7) for k,t in enumerate(targets)])
    models={k:o.Online(N,keys) for k in ('random','active','balanced')};start=time.perf_counter()
    for j in range(12):
        for _ in range(40):
            pool=np.array([sample(rng,1,8) for _ in range(16)]);choices=(pool[0],choose(models['active'],j,pool),sample(rng,9,15))
            for model,x in zip(models.values(),choices):model.observe(j,x,outcome(x,laws[j]))
        for _ in range(20):
            x=sample(rng,1,8);y=outcome(x,laws[j]);
            for model in models.values():model.observe(j,x,y,True)
    for model in models.values():model.consolidate()
    seconds=time.perf_counter()-start;records=[]
    for h in (1,5,15,40):
        for _ in range(128):
            x=sample(rng,9,12);actual=x.copy();states={k:x.copy() for k in models};seq=rng.integers(12,size=h)
            for j in seq:
                actual=outcome(actual,laws[j]);states={k:model.apply(states[k],keys[j]) for k,model in models.items()}
            for k,v in states.items():records.append(dict(seed=seed,horizon=h,method=k,exact=bool(np.array_equal(v,actual)),bit_accuracy=float((v==actual).mean())))
    return dict(seed=seed,seconds=seconds,coverage={k:float(np.mean([np.mean(a.sum(-1)>0) for a in model.stats.values()])) for k,model in models.items()}),records

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();worlds=[];rows=[]
    for i in range(16):
        w,v=run(143000+i);worlds.append(w);rows+=v;m.emit(event='world',**w)
    with (OUT/'records.json').open('x') as f:json.dump(dict(worlds=worlds,records=rows),f,separators=(',',':'))
    for h in (1,5,15,40):
        for name in ('random','active','balanced'):
            a=[v for v in rows if v['horizon']==h and v['method']==name];m.emit(event='test',horizon=h,method=name,n=len(a),exact=sum(v['exact'] for v in a),bit_accuracy=float(np.mean([v['bit_accuracy'] for v in a])))
    m.emit(event='completed',coverage={k:float(np.mean([w['coverage'][k] for w in worlds])) for k in worlds[0]['coverage']},records=len(rows),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
