"""Concept binding across independent sensors and learned cue dynamics.

Learner sees only streams A/B, cue patterns, and paired before/after states.
No entity IDs, action IDs or true mapping reach the learner. Synthetic OR
composition and XOR transitions are supplied by the simulator as test biases.
"""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('morph',Path(__file__).with_name('audit-m1-event-morphogenesis.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=Path('.axon-memory/m1-grounded-concept-dynamics-20261214')

def active(x,p):
    r=np.zeros(len(p),bool);r[m.decode(x,p)]=True;return r

def bind(p,q,scenes):
    joint=np.zeros((len(p),len(q)),np.uint16);a=np.zeros(len(p),np.uint16);b=np.zeros(len(q),np.uint16)
    for x,y in scenes:
        u=active(x,p);v=active(y,q);joint+=u[:,None]&v[None,:];a+=u;b+=v
    # Local association strength, normalized for unequal activation frequency.
    sim=joint/np.sqrt(np.maximum(1,a.astype(float)[:,None]*b[None,:]));mapping=np.full(len(p),-1,int)
    if len(q):
        for j,row in enumerate(sim):
            k=int(row.argmax())
            if row[k]>.55:mapping[j]=k
    return mapping,joint.nbytes+a.nbytes+b.nbytes

def transfer(z,q,links,d):return m.render([links[j] for j in np.flatnonzero(z) if links[j]>=0],q,d)

class Dynamics:
    def __init__(self,n):self.cues=m.Tissue(64,gate=.45,cap=32);self.n=n;self.stats=[];self.count=[]
    def observe(self,cue,before,after):
        self.cues.event(cue)
        p=self.cues.prototypes();scores=(p&cue).sum(1)/np.maximum(1,(p|cue).sum(1));j=int(scores.argmax())
        while len(self.stats)<len(p):self.stats.append(np.zeros(self.n,np.uint16));self.count.append(0)
        self.stats[j]+=before^after;self.count[j]+=1
    def consolidate(self):
        p=self.cues.prototypes();ids=[j for j,n in enumerate(self.count) if n>=3]
        self.keys=p[ids];self.rules=np.array([self.stats[j]>=.5*self.count[j] for j in ids],bool).reshape(-1,self.n)
    def apply(self,state,cue):
        if not len(self.keys):return state.copy()
        scores=(self.keys&cue).sum(1)/np.maximum(1,(self.keys|cue).sum(1));j=int(scores.argmax());return state^self.rules[j] if scores[j]>=.4 else state.copy()

def run(seed):
    rng=np.random.default_rng(m.SEED+seed);a=m.World(rng);b=m.World(rng);cues=np.zeros((12,64),bool);actions=[]
    for x in cues:x[rng.choice(64,10,replace=False)]=True;actions.append(set(rng.choice(24,2,replace=False).tolist()))
    p=m.Tissue(a.d);q=m.Tissue(b.d)
    # Independent single-change streams, not cross-modal labels.
    for _ in range(240):
        x,y=a.pair(int(rng.integers(0,3)),.004);p.observe(x,y);x,y=b.pair(int(rng.integers(0,3)),.004);q.observe(x,y)
    p=p.consolidate();q=q.consolidate();pairs=[]
    # Individually ambiguous paired experiences (three or four entities).
    for _ in range(192):
        ids=rng.choice(24,int(rng.integers(3,5)),replace=False).tolist();pairs.append((a.scene(ids,.004),b.scene(ids,.004)))
    links,link_bytes=bind(p,q,pairs);shuffle=rng.permutation(len(pairs));bad,_=bind(p,q,[(x,pairs[j][1]) for (x,_),j in zip(pairs,shuffle)]);dyn=Dynamics(len(p));demos=[]
    for _ in range(240):
        j=int(rng.integers(12));ids=set(rng.choice(24,int(rng.integers(0,3)),replace=False).tolist());x=a.scene(ids,.004);y=a.scene(ids^actions[j],.004);cue=cues[j]^(rng.random(64)<.004);dyn.observe(cue,active(x,p),active(y,p));demos.append((cue,x,y))
    dyn.consolidate();scores=[]
    for n in (5,7):
        for horizon in (0,1,3,5):
            for _ in range(48):
                ids=set(rng.choice(24,n,replace=False).tolist());x=a.scene(ids,.008);state=active(x,p);target=set(ids);raw=x.copy();seq=rng.choice(12,horizon,replace=True)
                for j in seq:
                    cue=cues[j]^(rng.random(64)<.008);target^=actions[j];state=dyn.apply(state,cue)
                    # Nearest cue episode transfers observed raw change mask.
                    k=max(range(len(demos)),key=lambda k:m.f1(cue,demos[k][0]));_,before,after=demos[k];raw=(raw&~(before&~after))|(after&~before)
                y=b.scene(target);z=transfer(state,q,links,b.d);wrong=transfer(state,q,bad,b.d);direct=transfer(active(raw,p),q,links,b.d)
                for name,pred in [('grounded',z),('shuffled',wrong),('episodic-delta',direct)]:scores.append(dict(seed=seed,n=n,horizon=horizon,method=name,exact=bool(np.array_equal(pred,y)),f1=m.f1(pred,y)))
    # Best matching latent IDs are scoring only; not used for mapping or action learning.
    exact_links=sum(np.array_equal(x,a.motifs[j]) and links[i]>=0 and np.array_equal(q[links[i]],b.motifs[j]) for i,x in enumerate(p) for j in range(24));
    return dict(seed=seed,concept_a=len(p),concept_b=len(q),exact_links=exact_links,action_concepts=len(dyn.keys),consolidated_bytes=len(p)*24+len(q)*24+len(links)+len(dyn.keys)*(8+(len(p)+7)//8),association_stats_bytes=link_bytes),scores

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();worlds=[];records=[]
    for i in range(16):
        w,r=run(71000+i);worlds.append(w);records.extend(r);m.emit(event='world',**w)
    with (OUT/'records.json').open('x') as f:json.dump(dict(worlds=worlds,records=records),f,separators=(',',':'))
    m.emit(event='growth',**{k:float(np.mean([w[k] for w in worlds])) for k in worlds[0] if k!='seed'})
    for h in (0,1,3,5):
        for name in ('grounded','shuffled','episodic-delta'):
            a=[r for r in records if r['horizon']==h and r['method']==name];m.emit(event='test',horizon=h,method=name,n=len(a),exact=sum(r['exact'] for r in a),f1=float(np.mean([r['f1'] for r in a])))
    m.emit(event='completed',records=len(records),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
