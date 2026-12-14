"""Discover hidden local interaction graphs through bounded interventions.

The first-stage tissue is trained on separate homogeneous graphs. New graphs
are mixed and never supplied to discovery; they are accessible only to the
simulator and scoring. Known state channels, bounded degree, and a calibrated
edge-weight family are inductive biases, not learned perceptual segmentation.
"""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('tissue',Path(__file__).with_name('audit-m1-causal-tissue.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
OUT=Path('.axon-memory/m1-causal-discovery-20261214')


def estimate(probes,observations,degree,method):
    """Each receiving node independently estimates its incoming coefficients."""
    n=probes.shape[1];out=np.zeros((n,n))
    if method=='ridge':
        out=(probes.T@np.linalg.solve(probes@probes.T+.01*np.eye(len(probes)),observations)).T
        np.fill_diagonal(out,0.)
        return out
    for i in range(n):
        y=observations[:,i];r=y.copy();cols=[]
        for _ in range(degree):
            score=np.abs(probes.T@r);score[i]=-1.;score[cols]=-1.
            j=int(score.argmax());cols.append(j)
            values=np.linalg.lstsq(probes[:,cols],y,rcond=None)[0]
            r=y-probes[:,cols]@values
        out[i,cols]=values
    return out


def identify(model,observations,probes,degree,method):
    # Remove the learned self term. Compare coefficients to learned channel
    # signatures, without reading simulator weights or edge labels.
    residual=observations-probes*model.w[1]
    coef=estimate(probes,residual,degree,method)
    n=len(coef);e=np.zeros((2,n,n));signatures=np.array([0.,model.w[2]/3,model.w[3]/3])
    for i in range(n):
        labels=np.argmin(np.abs(coef[i,:,None]-signatures),axis=1);labels[i]=0
        for k in range(2):e[k,i,labels==k+1]=1/3
    return e


def scores(law,model,e,true,seed):
    rng=np.random.default_rng(seed);n=e.shape[1];correct=((e!=0)&(true!=0)).sum();pred=(e!=0).sum();actual=(true!=0).sum()
    f1=float(2*correct/max(pred+actual,1));whole=float(np.all(e==true,axis=(0,2)).mean());error=0.;effect=0.;roll=0.
    choices=t.actions(n)
    for _ in range(20):
        x=rng.uniform(-.8,.8,n);a=choices[int(rng.integers(len(choices)))];b=choices[int(rng.integers(len(choices)))];y=law.step(x,a,true);yb=law.step(x,b,true)
        yp=model.predict(x,a,e);bp=model.predict(x,b,e);error+=np.mean((yp-y)**2);effect+=np.mean(((bp-yp)-(yb-y))**2)
        real=x.copy();estimated=x.copy()
        for _ in range(12):
            v=choices[int(rng.integers(len(choices)))];real=law.step(real,v,true);estimated=model.predict(estimated,v,e)
        roll+=np.mean((estimated-real)**2)
    return dict(edge_f1=f1,complete_nodes=whole,mse=float(error/20),counterfactual_mse=float(effect/20),rollout_mse=float(roll/20))


def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter();records=[]
    for i in range(12):
        law=t.Law(np.random.default_rng(t.SEED+40000+i));model=t.train(law,t.SEED+41000+i,True)[0][0]
        for n in (32,128):
            rng=np.random.default_rng(t.SEED+42000+i+n);e=t.topology(rng,n,2);zero=np.zeros(n)
            # Paired state interventions: central difference cancels even terms
            # for this simulator, but the estimator receives only observations.
            # All methods receive exactly the same queries and noise.
            probes=rng.choice([-1.,1.],size=(64,n));eps=.1
            responses=np.stack([(law.step(eps*x,zero,e)-law.step(-eps*x,zero,e))/(2*eps) for x in probes])
            noise=rng.normal(0,.02,responses.shape)
            for noisy in (False,True):
                observed=responses+noise if noisy else responses
                for m in (8,16,32,64):
                    for method in ('ridge','sparse'):
                        est=identify(model,observed[:m],probes[:m],3,method)
                        records.append(dict(seed=i,n=n,probes=m,transitions=2*m,noisy=noisy,method=method,**scores(law,model,est,e,t.SEED+43000+i)))
                # Upper bound for learned dynamics, not a competing learner.
                records.append(dict(seed=i,n=n,probes=0,transitions=0,noisy=noisy,method='known-topology',**scores(law,model,e,e,t.SEED+43000+i)))
    with (OUT/'records.json').open('x') as f:json.dump(records,f,indent=2)
    for n in (32,128):
        for noisy in (False,True):
            for method in ('ridge','sparse','known-topology'):
                for m in ((0,) if method=='known-topology' else (8,16,32,64)):
                    rows=[r for r in records if (r['n'],r['noisy'],r['method'],r['probes'])==(n,noisy,method,m)]
                    t.emit(event='aggregate',n=n,noisy=noisy,method=method,probes=m,transitions=2*m,seeds=len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in ('edge_f1','complete_nodes','mse','counterfactual_mse','rollout_mse')})
    t.emit(event='completed',records=len(records),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
