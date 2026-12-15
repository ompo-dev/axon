"""Fresh matched native fixture for streaming multi-cause development."""
import hashlib
import importlib.util
from pathlib import Path
import struct
import numpy as np

spec=importlib.util.spec_from_file_location('sparse',Path(__file__).with_name('audit-m1-sparse-morphogenesis.py'))
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);m=s.m

def bits(x):return np.packbits(x,bitorder='little').tobytes()

def main():
    out=s.OUT/'native-fixture.bin';exact=0
    with out.open('xb') as f:
        f.write(b'AXEV0002');f.write(struct.pack('<I',8))
        for seed in range(8):
            rng=np.random.default_rng(m.SEED+81000+seed);w=m.World(rng);t=s.Tissue(w.d);f.write(struct.pack('<I',240))
            for _ in range(240):
                before=set(rng.choice(w.n,int(rng.integers(0,4)),replace=False).tolist());changed=set(rng.choice(w.n,int(rng.integers(2,4)),replace=False).tolist());a=w.scene(before,.004);b=w.scene(before^changed,.004);f.write(bits(a)+bits(b))
                for d in (b&~a,a&~b):
                    if d.sum()>=4:t.observe(d)
            p=t.develop(.65);f.write(struct.pack('<I',len(p)));f.write(b''.join(bits(x) for x in p));f.write(struct.pack('<I',64))
            for _ in range(64):
                changed=set(rng.choice(w.n,2,replace=False).tolist());other=[j for j in range(w.n) if j not in changed];a=set(rng.choice(other,2,replace=False).tolist());c=set(rng.choice(other,7,replace=False).tolist());init={j for j in changed if rng.random()<.5};a|=init;c|=init;x,y,z=[w.scene(v,.008) for v in (a,a^changed,c)];target=w.scene(c^changed);pred=m.analogy(x,y,z,p);exact+=np.array_equal(pred,target);f.write(b''.join(bits(v) for v in (x,y,z,target,pred)))
    print('fixture',out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest(),'exact',exact)

if __name__=='__main__':main()
