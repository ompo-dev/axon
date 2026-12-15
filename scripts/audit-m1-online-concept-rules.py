"""Bounded streaming contingency circuits and perception repair.

Two phases introduce disjoint sets of sensory action cues. No world entity or
action IDs reach learners. Compare matched batch and streaming rule discovery,
and independently measure the effect of iterative sensory reconstruction.
"""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('rules',Path(__file__).with_name('audit-m1-discovered-transition-rules.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r);g=r.g;m=r.m
OUT=Path('.axon-memory/m1-online-concept-rules-20261214')

def refined(x,p):
    # Minimize residual sensory energy plus a sparsity penalty, starting from
    # the existing competitive decoder. Single-coordinate changes are local;
    # no true concept count, labels, or target outcome enter the search.
    z=g.active(x,p);cover=p[z].sum(0).astype(np.int16)
    for _ in range(6):
        changed=False
        for j,pattern in enumerate(p):
            d=cover[pattern];sensor=x[pattern]
            if z[j]:
                unique=d==1;gain=2*np.sum(unique&~sensor)-np.sum(unique&sensor)+.75
                if gain>0:cover[pattern]-=1;z[j]=False;changed=True
            else:
                uncovered=d==0;gain=np.sum(uncovered&sensor)-2*np.sum(uncovered&~sensor)-.75
                if gain>0:cover[pattern]+=1;z[j]=True;changed=True
        if not changed:break
    return z

class Online:
    def __init__(self,n,keys):self.n=n;self.keys=keys;self.stats={};self.val={};self.tables=[[] for _ in keys];self.events=0
    def observe(self,k,x,y,validation=False):
        if k<0:return
        bank=self.val if validation else self.stats;n=self.n
        if k not in bank:bank[k]=np.zeros((n,n,4,2),np.uint8)
        a=bank[k];idx=2*x[:,None].astype(np.uint8)+x[None,:].astype(np.uint8);rows=np.arange(n)[:,None];cols=np.arange(n)[None,:]
        # Decay only the addressed cue circuit; absent cues do not forget.
        if a.max()>=250:a//=2
        a[rows,cols,idx,y[:,None].astype(np.uint8)]+=1;self.events+=1
    def consolidate(self):
        n=self.n
        for k,a in self.stats.items():
            if k not in self.val:continue
            b=self.val[k];rules=[]
            for target in range(n):
                train=a[target].astype(np.int32);val=b[target].astype(np.int32);seen=train.sum(-1);yes=np.where(seen>0,train[:,:,1]*2>seen,np.arange(4)[None,:]>=2);tables=yes@np.array([1,2,4,8]);errors=np.where(yes,val[:,:,0],val[:,:,1]).sum(1)
                # Same selection objective and deterministic tie order as batch.
                cost=np.where(np.isin(tables,[0,15,3]),1,np.where(np.isin(tables,[5,10]),2,3));score=errors+.35*cost;identity=int(val[0,:2,1].sum()+val[0,2:,0].sum());source=int(score.argmin())
                if score[source]<identity:rules.append((target,source,int(tables[source])))
            self.tables[k]=rules
    def apply(self,state,cue):
        k=r.cue_index(self.keys,cue);out=state.copy()
        if k>=0:
            for t,s,b in self.tables[k]:out[t]=bool((b>>(2*int(state[t])+int(state[s])))&1)
        return out
    def bytes(self):return sum(a.nbytes for bank in (self.stats,self.val) for a in bank.values())

def run(seed):
    rng=np.random.default_rng(m.SEED+seed);a=m.World(rng);b=m.World(rng);cues=np.zeros((12,64),bool);laws=[]
    for j,c in enumerate(cues):
        c[rng.choice(64,10,replace=False)]=True;targets=rng.choice(24,2,replace=False);laws.append([(int(t),int(rng.choice([i for i in range(24) if i!=t])),(2*j+k)%7) for k,t in enumerate(targets)])
    p=m.Tissue(a.d);q=m.Tissue(b.d);cue_tissue=m.Tissue(64,gate=.45,cap=32)
    for _ in range(240):
        x,y=a.pair(int(rng.integers(0,3)),.004);p.observe(x,y);x,y=b.pair(int(rng.integers(0,3)),.004);q.observe(x,y)
        j=int(rng.integers(12));cue_tissue.event(cues[j]^(rng.random(64)<.004))
    p=p.consolidate();q=q.consolidate();keys=cue_tissue.consolidate();pairs=[]
    for _ in range(192):
        ids=rng.choice(24,int(rng.integers(3,5)),replace=False).tolist();pairs.append((a.scene(ids,.004),b.scene(ids,.004)))
    links,_=g.bind(p,q,pairs);plain=Online(len(p),keys);repair=Online(len(p),keys);train=[];val=[];records=[];time_online=0.;time_repair=0.;frozen={}
    for phase in (0,1):
        for step in range(600):
            j=int(rng.integers(phase*6,phase*6+6));ids=set(rng.choice(24,int(rng.integers(1,9)),replace=False).tolist());x=a.scene(ids,.004);y=a.scene(r.private_action(ids,laws[j]),.004);cue=cues[j]^(rng.random(64)<.004);k=r.cue_index(keys,cue);u=g.active(x,p);v=g.active(y,p);validation=step>=480
            (val if validation else train).append((k,u,v))
            t=time.perf_counter();plain.observe(k,u,v,validation);time_online+=time.perf_counter()-t
            t=time.perf_counter();repair.observe(k,refined(x,p),refined(y,p),validation);time_repair+=time.perf_counter()-t
        t=time.perf_counter();plain.consolidate();time_online+=time.perf_counter()-t;t=time.perf_counter();repair.consolidate();time_repair+=time.perf_counter()-t
        if phase==0:frozen={k:tuple(plain.tables[k]) for k in plain.stats}
    retained=sum(tuple(plain.tables[k])==v for k,v in frozen.items());batch=r.Rules(len(p));t=time.perf_counter();batch.fit(keys,train,val);batch_time=time.perf_counter()-t
    # Compare all learned tables; mismatches can arise from finite counter decay.
    parity=sum(x==y for x,y in zip(plain.tables,batch.tables));n=len(keys)
    for horizon in (1,5,15):
        for _ in range(96):
            ids=set(rng.choice(24,int(rng.integers(9,13)),replace=False).tolist());x=a.scene(ids,.008);z=g.active(x,p);states=[z.copy(),z.copy(),refined(x,p)];target=ids.copy();seq=rng.choice(12,horizon,replace=True)
            for j in seq:
                cue=cues[j]^(rng.random(64)<.008);target=r.private_action(target,laws[j]);states=[model.apply(state,cue) for model,state in zip((batch,plain,repair),states)]
            y=b.scene(target)
            for name,state in zip(('batch','online','online-refined'),states):
                est=g.transfer(state,q,links,b.d);records.append(dict(seed=seed,horizon=horizon,method=name,exact=bool(np.array_equal(est,y)),f1=m.f1(est,y)))
    return dict(seed=seed,cues=n,table_parity=parity,retained=retained,old_cues=len(frozen),online_bytes=plain.bytes(),rules=sum(len(v) for v in plain.tables),online_seconds=time_online,repair_seconds=time_repair,batch_seconds=batch_time),records

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();worlds=[];records=[]
    for i in range(12):
        w,v=run(104000+i);worlds.append(w);records+=v;m.emit(event='world',**w)
    with (OUT/'records.json').open('x') as f:json.dump(dict(worlds=worlds,records=records),f,separators=(',',':'))
    for h in (1,5,15):
        for name in ('batch','online','online-refined'):
            a=[v for v in records if v['horizon']==h and v['method']==name];m.emit(event='test',horizon=h,method=name,n=len(a),exact=sum(v['exact'] for v in a),f1=float(np.mean([v['f1'] for v in a])))
    m.emit(event='completed',table_parity=sum(v['table_parity'] for v in worlds),cues=sum(v['cues'] for v in worlds),retained=sum(v['retained'] for v in worlds),old_cues=sum(v['old_cues'] for v in worlds),mean_online_bytes=float(np.mean([v['online_bytes'] for v in worlds])),mean_rule_bytes=float(np.mean([3*v['rules'] for v in worlds])),online_seconds=sum(v['online_seconds'] for v in worlds),batch_seconds=sum(v['batch_seconds'] for v in worlds),repair_seconds=sum(v['repair_seconds'] for v in worlds),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
