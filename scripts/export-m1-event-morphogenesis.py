"""Independent matched fixture for the native local-event learner."""
import hashlib
import importlib.util
from pathlib import Path
import struct
import numpy as np

spec=importlib.util.spec_from_file_location('morph',Path(__file__).with_name('audit-m1-event-morphogenesis.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=m.OUT/'native-fixture.bin'

def pack(x):return np.packbits(x,bitorder='little').tobytes()

def main():
    with OUT.open('xb') as f:
        f.write(b'AXEV0001');f.write(struct.pack('<I',8));perfect=0;exact=0
        for seed in range(8):
            rng=np.random.default_rng(m.SEED+47000+seed);world=m.World(rng);t=m.Tissue(world.d)
            f.write(struct.pack('<I',192))
            for _ in range(192):
                a,b=world.pair(int(rng.integers(0,3)),.004);t.observe(a,b);f.write(pack(a));f.write(pack(b))
            p=t.consolidate();f.write(struct.pack('<I',len(p)));f.write(b''.join(pack(a) for a in p));perfect+=sum(any(np.array_equal(a,b) for b in p) for a in world.motifs)
            f.write(struct.pack('<I',64))
            for _ in range(64):
                j=int(rng.integers(world.n));others=[v for v in range(world.n) if v!=j];a=set(rng.choice(others,2,replace=False).tolist());c=set(rng.choice(others,7,replace=False).tolist())
                if rng.random()<.5:a.add(j);c.add(j)
                x,y,z=[world.scene(v,.008) for v in (a,a^{j},c)];target=world.scene(c^{j});answer=m.analogy(x,y,z,p);exact+=np.array_equal(answer,target)
                f.write(b''.join(pack(v) for v in (x,y,z,target,answer)))
    print('fixture',OUT.stat().st_size,hashlib.sha256(OUT.read_bytes()).hexdigest(),'perfect',perfect,'exact',exact)

if __name__=='__main__':main()
