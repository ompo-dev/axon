"""Export matched observations and a NumPy reference for the native QR learner."""
import importlib.util
import json
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('tissue',Path(__file__).with_name('audit-m1-causal-tissue.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
OUT=t.OUT/'native-fixture.json'

def rows(law,rng,n,kind):
    e=t.topology(rng,n,kind);x=rng.uniform(-.85,.85,n);a=t.actions(n)[int(rng.integers(2*n+1))];y=law.step(x,a,e);h,k=e@x
    return [(np.array([v,p,q,b],dtype=np.float32).tolist(),float(np.float32(z))) for v,p,q,b,z in zip(x,h,k,a,y)]

def phi(x):
    v,h,k,a=map(float,x);return np.array([1.,v,h,k,a,v*h,v*k,h*h,k*k,v*a,h*a,k*a,v*v])

def main():
    worlds=[]
    for i in range(12):
        law=t.Law(np.random.default_rng(t.SEED+60000+i));rng=np.random.default_rng(t.SEED+61000+i)
        train=[r for j in range(24) for r in rows(law,rng,8,j%2)];test=[r for _ in range(8) for r in rows(law,rng,128,2)]
        x=np.stack([phi(v) for v,_ in train]);y=np.array([y for _,y in train]);w=np.linalg.solve(x.T@x+.01*np.eye(13),x.T@y)
        worlds.append(dict(train=[dict(x=v,y=y) for v,y in train],test=[dict(x=v,y=y,reference=float(np.clip(phi(v)@w,-1,1))) for v,y in test]))
    with OUT.open('x') as f:json.dump(worlds,f,separators=(',',':'))
    print('worlds',len(worlds),'train',192,'test',1024,'bytes',OUT.stat().st_size)

if __name__=='__main__':main()
