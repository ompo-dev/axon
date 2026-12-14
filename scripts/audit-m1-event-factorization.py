"""Factor composite sensory events through recurring intersections.

Each training pair changes two or three unknown entities together, with
overlapping sensors and independent noise. No single-entity examples or labels.
The learner has a bounded event buffer and births from recurrent local traces.
"""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('morph',Path(__file__).with_name('audit-m1-event-morphogenesis.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=Path('.axon-memory/m1-event-factorization-20261214');SEED=20261214

def grow(events,cap=64):
    # Pair intersections are seeds. Recurrent support across independent
    # events chooses a circuit; only the explained evidence is consumed.
    # No motif width or count known; min width and budgets are priors.
    x=np.array(events,bool);res=x.copy();p=[];births=0
    while len(p)<cap:
        # Work on residual events: discard weak fragments and duplicate seeds.
        ids=np.flatnonzero(res.sum(1)>=4)
        if len(ids)<4:break
        a=res[ids];i,j=np.triu_indices(len(a),1);seeds=a[i]&a[j];seeds=seeds[seeds.sum(1)>=4]
        if not len(seeds):break
        seeds=np.unique(seeds,axis=0);width=seeds.sum(1)
        # Support from events containing nearly all of the proposed circuit.
        # Use dense integer products here for the scientific probe only.
        matches=seeds.astype(np.int16)@a.astype(np.int16).T;support=(matches>=np.ceil(width[:,None]*.8)).sum(1)
        score=(width-2)*np.maximum(support-2,0);k=int(score.argmax())
        if score[k]<=0 or support[k]<4:break
        seed=seeds[k];members=matches[k]>=np.ceil(width[k]*.8);consensus=a[members].mean(0)>=.65
        if consensus.sum()<4:break
        if not any(m.f1(consensus,b)>.85 for b in p):p.append(consensus);births+=1
        # Consume only channels explained by the chosen assembly, only in
        # events that support it. Unexplained events can form new assemblies.
        selected=ids[members];res[selected]&=~consensus
    return np.array(p,bool).reshape(-1,x.shape[1]),births,int(res.sum())

def run(seed):
    rng=np.random.default_rng(SEED+seed);w=m.World(rng,n=24,d=192);events=[];naive=m.Tissue(w.d);examples=[]
    for _ in range(240):
        before=set(rng.choice(w.n,int(rng.integers(0,4)),replace=False).tolist());changed=set(rng.choice(w.n,int(rng.integers(2,4)),replace=False).tolist());after=before^changed
        a=w.scene(before,.004);b=w.scene(after,.004);examples.extend((a,b));naive.observe(a,b)
        for d in (b&~a,a&~b):
            if d.sum()>=4:events.append(d)
    p,births,residue=grow(events);control=naive.consolidate();records=[];flat=np.array(examples)
    purity=[max(m.f1(a,b) for b in w.motifs) for a in p];coverage=[max((m.f1(a,b) for b in p),default=0.) for a in w.motifs]
    for k in (3,7):
        for noisy in (False,True):
            for _ in range(48):
                changed=set(rng.choice(w.n,2,replace=False).tolist());others=[v for v in range(w.n) if v not in changed];a=set(rng.choice(others,2,replace=False).tolist());c=set(rng.choice(others,k,replace=False).tolist());initial=set(j for j in changed if rng.random()<.5);a|=initial;c|=initial;b=a^changed;d=c^changed
                noise=.008 if noisy else 0.;x,y,z=[w.scene(v,noise) for v in (a,b,c)];target=w.scene(d)
                direct=(z&~(x&~y))|(y&~x);best=int(np.argmax(2*(flat&z).sum(1)/np.maximum(1,flat.sum(1)+z.sum())))
                for name,estimate in [('direct',direct),('episode',flat[best]),('single-event-growth',m.analogy(x,y,z,control)),('factorized',m.analogy(x,y,z,p))]:records.append(dict(seed=seed,k=k,noisy=noisy,method=name,f1=m.f1(estimate,target),exact=bool(np.array_equal(estimate,target))))
    return dict(seed=seed,concepts=len(p),births=births,purity=float(np.mean(purity)) if purity else 0.,coverage=float(np.mean(coverage)),perfect=sum(v==1 for v in coverage),packed_bytes=len(p)*24,event_count=len(events),buffer_bytes=len(events)*24,residual=residue),records

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();worlds=[];records=[]
    for seed in range(12):
        w,r=run(seed+31000);worlds.append(w);records.extend(r);m.emit(event='world',**w)
    with (OUT/'records.json').open('x') as f:json.dump(dict(worlds=worlds,records=records),f,separators=(',',':'))
    m.emit(event='growth',seeds=len(worlds),**{k:float(np.mean([w[k] for w in worlds])) for k in ('concepts','purity','coverage','perfect','packed_bytes','buffer_bytes','residual')})
    for k in (3,7):
        for noisy in (False,True):
            for name in ('direct','episode','single-event-growth','factorized'):
                a=[r for r in records if (r['k'],r['noisy'],r['method'])==(k,noisy,name)];m.emit(event='evaluation',k=k,noisy=noisy,method=name,n=len(a),f1=float(np.mean([r['f1'] for r in a])),exact=sum(r['exact'] for r in a))
    m.emit(event='completed',records=len(records),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
