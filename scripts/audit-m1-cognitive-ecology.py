"""Bounded latent-law discovery, memory reuse and mental simulation.

The bank does not see world identities. Birth is driven by prediction error.
Oracle IDs and actual dynamics are only used in labeled controls and scoring.
"""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('tissue',Path(__file__).with_name('audit-m1-causal-tissue.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
OUT=Path('.axon-memory/m1-cognitive-ecology-20261214')
THRESHOLD=.0004;CAP=6;MATURE=32

class Bank:
    def __init__(self):self.models=[t.Tissue('typed','rls')];self.active=0;self.births=0
    def predict(self,x,a,e):return self.models[self.active].predict(x,a,e)
    def route(self,x,a,e,y):
        errors=[float(np.mean((m.predict(x,a,e)-y)**2)) for m in self.models]
        return int(np.argmin(errors)),min(errors)
    def observe(self,x,a,e,y):
        i,err=self.route(x,a,e,y)
        # An immature circuit must receive enough evidence to be evaluated.
        if err>THRESHOLD:
            immature=[i for i,m in enumerate(self.models) if m.n<MATURE]
            if immature:i=immature[-1]
            elif len(self.models)<CAP:
                self.models.append(t.Tissue('typed','rls'));self.births+=1;i=len(self.models)-1
        self.active=i;self.models[i].learn(x,a,e,y)
    def size(self):return sum(m.size() for m in self.models)

def rollout(step,x,acts,edges):
    for a in acts:x=step(x,a,edges)
    return x

def imagine(step,x,e,target,horizon,width):
    choices=t.actions(len(x));front=[(x,())];work=0
    for _ in range(horizon):
        options=[]
        for state,seq in front:
            for j,a in enumerate(choices):
                after=step(state,a,e);work+=1;options.append((float(np.mean((after-target)**2)),after,seq+(j,)))
        options.sort(key=lambda v:v[0]);front=[(v,s) for _,v,s in options[:width]]
    return [choices[i] for i in front[0][1]],work

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();records=[];planning=[]
    for seed in range(16):
        rng=np.random.default_rng(t.SEED+50000+seed);laws=[t.Law(rng) for _ in range(3)];bank=Bank();single=t.Tissue('typed','rls');forget=t.Tissue('typed','rls');oracle=[t.Tissue('typed','rls') for _ in laws]
        order=(0,1,2,1,0,2,0,1,2);errors=np.zeros((len(order),4));routing=[];n=8;actions=t.actions(n)
        for block,world in enumerate(order):
            law=laws[world];routes=[]
            for s in range(20):
                e=t.topology(rng,n,s%2);x=rng.uniform(-.85,.85,n);a=actions[int(rng.integers(len(actions)))];y=law.step(x,a,e);obs=y+rng.normal(0,.005,n)
                models=[bank,single,forget,oracle[world]]
                errors[block]+=[np.mean((m.predict(x,a,e)-y)**2) for m in models]
                bank.observe(x,a,e,obs);routes.append(bank.active);single.learn(x,a,e,obs);forget.p/=.94;forget.learn(x,a,e,obs);oracle[world].learn(x,a,e,obs)
            routing.append(routes)
        # Retention on new mixed graphs: one calibration transition determines
        # the route. No updates after calibration, no true regime label supplied.
        retained=np.zeros((3,4));selected=[]
        for world,law in enumerate(laws):
            n=32;e=t.topology(rng,n,2);x=rng.uniform(-.85,.85,n);a=t.actions(n)[int(rng.integers(2*n+1))];obs=law.step(x,a,e)+rng.normal(0,.005,n);k,_=bank.route(x,a,e,obs);selected.append(k)
            for _ in range(40):
                e=t.topology(rng,n,2);x=rng.uniform(-.85,.85,n);a=t.actions(n)[int(rng.integers(2*n+1))];y=law.step(x,a,e)
                retained[world]+=[np.mean((m.predict(x,a,e)-y)**2) for m in [bank.models[k],single,forget,oracle[world]]]
        records.append(dict(seed=seed,models=len(bank.models),bytes=bank.size(),prequential=(errors/20).tolist(),retention=(retained/40).tolist(),routes=routing,selected=selected))
        # Planning uses the inferred memory and a new topology, not the oracle.
        # The desired state is reachable by a hidden sequence of three actions.
        for world,law in enumerate(laws):
            m=bank.models[selected[world]];n=8;choices=t.actions(n)
            for _ in range(8):
                e=t.topology(rng,n,2);x=rng.uniform(-.85,.85,n);target=rollout(law.step,x,[choices[int(rng.integers(len(choices)))] for _ in range(3)],e)
                for name,step,width in [('greedy',m.predict,1),('imagination',m.predict,16),('oracle-beam',law.step,16)]:
                    seq,work=imagine(step,x,e,target,3,width);pred=rollout(step,x,seq,e);actual=rollout(law.step,x,seq,e)
                    planning.append(dict(seed=seed,world=world,method=name,work=work,error=float(np.mean((actual-target)**2)),prediction_error=float(np.mean((pred-actual)**2))))
                # Same model rollout budget as beam search, open-loop random search.
                work=17+16*17*2;best=None
                for _ in range(work//3):
                    seq=[choices[int(rng.integers(len(choices)))] for _ in range(3)];pred=rollout(m.predict,x,seq,e);score=float(np.mean((pred-target)**2))
                    if best is None or score<best[0]:best=(score,seq,pred)
                _,seq,pred=best;actual=rollout(law.step,x,seq,e);planning.append(dict(seed=seed,world=world,method='random-search',work=3*(work//3),error=float(np.mean((actual-target)**2)),prediction_error=float(np.mean((pred-actual)**2))))
        if seed%4==0:t.emit(event='progress',seed=seed,memories=len(bank.models),seconds=time.perf_counter()-start)
    with (OUT/'records.json').open('x') as f:json.dump(dict(worlds=records,planning=planning),f,indent=2)
    for i,name in enumerate(['bank','single','forgetting','oracle-labels']):
        pre=np.array([v['prequential'] for v in records]);ret=np.array([v['retention'] for v in records]);t.emit(event='memory',method=name,prequential_mse=float(pre[:,:,i].mean()),recall_mse=float(ret[:,:,i].mean()))
    for name in ('greedy','imagination','oracle-beam','random-search'):
        rows=[v for v in planning if v['method']==name];t.emit(event='planning',method=name,n=len(rows),work=rows[0]['work'],mse=float(np.mean([v['error'] for v in rows])),success=float(np.mean([v['error']<1e-8 for v in rows])),prediction_mse=float(np.mean([v['prediction_error'] for v in rows])))
    t.emit(event='completed',seeds=len(records),mean_memories=float(np.mean([v['models'] for v in records])),max_memories=max(v['models'] for v in records),mean_bytes=float(np.mean([v['bytes'] for v in records])),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
