"""Independent native parity fixture at the concept-transition boundary."""
import importlib.util
import hashlib
import struct
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('online',Path(__file__).with_name('audit-m1-online-concept-rules.py'))
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o);m=o.m;r=o.r

def mask(x):return sum(int(v)<<j for j,v in enumerate(x))
def vec(ids,n):return np.array([j in ids for j in range(n)],bool)

def main():
    out=o.OUT/'native-fixture.bin';n=24;keys=np.eye(12,dtype=bool);exact=0
    with out.open('xb') as f:
        f.write(b'AXRL0001');f.write(struct.pack('<I',8))
        for seed in range(8):
            rng=np.random.default_rng(m.SEED+125000+seed);laws=[]
            for j in range(12):
                targets=rng.choice(n,2,replace=False);laws.append([(int(t),int(rng.choice([i for i in range(n) if i!=t])),(2*j+k)%7) for k,t in enumerate(targets)])
            model=o.Online(n,keys);f.write(struct.pack('<I',1200))
            for phase in (0,1):
                for step in range(600):
                    j=int(rng.integers(phase*6,phase*6+6));ids=set(rng.choice(n,int(rng.integers(1,9)),replace=False).tolist());x=vec(ids,n);y=vec(r.private_action(ids,laws[j]),n);validation=step>=480;model.observe(j,x,y,validation);f.write(struct.pack('<BBII',j,validation,mask(x),mask(y)))
            model.consolidate()
            for table in model.tables:
                f.write(struct.pack('<B',len(table)));f.write(bytes(v for rule in table for v in rule))
            f.write(struct.pack('<I',128))
            for _ in range(128):
                ids=set(rng.choice(n,int(rng.integers(9,13)),replace=False).tolist());x=vec(ids,n);z=x.copy();seq=rng.integers(12,size=15);actual=ids.copy()
                for j in seq:z=model.apply(z,keys[j]);actual=r.private_action(actual,laws[j])
                exact+=np.array_equal(z,vec(actual,n));f.write(struct.pack('<III',mask(x),mask(z),mask(vec(actual,n)))+bytes(seq.astype(np.uint8)))
    print('fixture',out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest(),'exact',exact)

if __name__=='__main__':main()
