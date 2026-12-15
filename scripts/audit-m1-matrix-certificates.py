"""Certificate, field and rank tests that connect planar geometry to matmul."""

import argparse
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

import numpy as np


F2_SHA = '70f09f349d8d2874ef0e0e089459c7320f5aa3eef277df5ffa67f573709db2da'
STRASSEN = (
    ((1,0,0,1),(1,0,0,1),(1,0,0,1)),
    ((0,0,1,1),(1,0,0,0),(0,0,1,-1)),
    ((1,0,0,0),(0,1,0,-1),(0,1,0,1)),
    ((0,0,0,1),(-1,0,1,0),(1,0,1,0)),
    ((1,1,0,0),(0,0,0,1),(-1,1,0,0)),
    ((-1,0,1,0),(1,1,0,0),(0,0,0,1)),
    ((0,1,0,-1),(0,0,1,1),(1,0,0,0)),
)
BUDGET = 3_000_000
SEED = 776943


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--probe',type=Path,required=True)
    cli.add_argument('--alphatensor',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    if hashlib.sha256(args.alphatensor.read_bytes()).hexdigest() != F2_SHA:
        raise ValueError('AlphaTensor factorization source changed')
    with np.load(args.alphatensor,allow_pickle=False) as archive:
        a,b,c = archive['4,4,4']
        # The release orders the last leg of the tensor as C[k,i].
        c = c.reshape((4,4,47)).swapaxes(0,1).reshape((16,47))
        alpha = np.stack((a.T,b.T,c.T),axis=1).tolist()
    kronecker = [[np.kron(np.reshape(x,(2,2)),np.reshape(y,(2,2))).ravel().tolist()
                  for x,y in zip(first,second,strict=True)]
                 for first in STRASSEN for second in STRASSEN]

    start = time.perf_counter_ns
    rng = random.Random(SEED)
    with subprocess.Popen([str(args.probe.resolve())],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True,encoding='utf-8') as proc:
        if proc.stdout.readline().strip()!='READY':
            raise RuntimeError('Native probe not ready')

        def query(op, **kwargs):
            payload = json.dumps(dict(op=op,**kwargs),separators=(',',':'))
            before = start()
            proc.stdin.write(payload+'\n')
            proc.stdin.flush()
            result = json.loads(proc.stdout.readline())
            return result, (start()-before)/1000

        suite = {}
        for name,n,domain,factors in (('strassen',2,'integers',STRASSEN),
            ('strassen_twice',4,'integers',kronecker),('alphatensor',4,'f2',alpha),
            ('alphatensor_integer_lift',4,'integers',alpha)):
            receipt, elapsed = query('certify',shape=[n]*3,domain=domain,factors=factors,budget=BUDGET)
            data = dict(products=len(factors),classical=n**3,certification_us=elapsed,receipt=receipt)
            suite[name] = data
            if name=='alphatensor_integer_lift':
                if receipt.get('valid') is not False:
                    raise ValueError(receipt)
                continue
            if receipt.get('valid') is not True:
                raise ValueError(receipt)
            direct, factored = [],[]
            for i in range(256):
                inputs = dict(left=[rng.randint(-32768,32768) for _ in range(n*n)],
                              right=[rng.randint(-32768,32768) for _ in range(n*n)])
                a,b = inputs['left'],inputs['right']
                expected = [sum(a[r*n+k]*b[k*n+c] for k in range(n))
                            for r in range(n) for c in range(n)]
                if domain=='f2':
                    expected = [v%2 for v in expected]
                received = {}
                jobs = [('multiply',dict(shape=[n]*3,domain=domain,**inputs),direct),
                        ('evaluate',inputs,factored)]
                for op,fields,timings in (jobs if i%2==0 else jobs[::-1]):
                    result, latency = query(op,**fields)
                    received[op] = result
                    timings.append(latency)
                if any(result.get('values')!=expected for result in received.values()):
                    raise ValueError(received)
            data.update(pairs=256,direct_p50_us=statistics.median(direct),
                        factor_p50_us=statistics.median(factored))

        geometry = {}
        for n in (2,3,4,8):
            identity = [int(i==j) for i in range(n) for j in range(n)]
            diagonal = [i if i==j else 0 for i in range(n) for j in range(n)]
            shift = [int(j==(i+1)%n) for i in range(n) for j in range(n)]
            for field in ('f2','prime65521'):
                rank,elapsed = query('geometry',shape=[n]*3,projection=[identity,diagonal,shift],
                                     field=field,budget=BUDGET)
                p = 2 if field=='f2' else 65521
                # With an identity block, eliminate two block rows. The
                # remaining commutator is a weighted cyclic permutation.
                nonzero = sum((i-(i+1)%n)%p!=0 for i in range(n))
                expected = 2*n*n+n*nonzero
                if rank.get('koszul_rank')!=expected:
                    raise ValueError(rank)
                geometry[f'{n}-{field}'] = dict(**rank,elapsed_us=elapsed)

        a,b,c = [0,0],[3,0],[0,4]
        source = [dict(sites=sites,cardinality=256) for sites in ([a,b],[b,c],[c,a])]
        target = [dict(sites=[a,b,c],cardinality=256),*source[1:]]
        layout,_ = query('restriction',source=source,target=target)
        if (layout['source']['twice_exact'],layout['target']['twice_exact'],layout['verdict']) != (
                192,240,'obstructed'):
            raise ValueError(layout)
        max_width = Decimal(0)
        with localcontext() as context:
            context.prec = 80
            for i in range(256):
                d = (1 << 64)-1 if i == 0 else rng.randrange(3,1 << 63)
                x,y = [rng.randint(-1_000_000,1_000_000) for _ in range(2)]
                data,_ = query('wire_cost',indices=[dict(sites=[[0,0],[x,y]],cardinality=d)])
                bounds = data['bounds']
                scale = Decimal(2)**bounds['fractional_bits']
                lo,hi = [Decimal(bounds[k])/scale for k in ('lower','upper')]
                exact = Decimal(x*x+y*y).sqrt()*Decimal(d).ln()/Decimal(2).ln()
                if not lo <= exact <= hi:
                    raise ValueError((data,str(exact)))
                max_width = max(max_width,hi-lo)
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError('Probe failed')

    evidence = dict(executable=hashlib.sha256(args.probe.read_bytes()).hexdigest(),
                    seed=SEED,factorizations=suite,geometry=geometry,layout=layout,
                    dyadic_cases=256,max_interval_width=str(max_width))
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(evidence,stream)
    print(json.dumps(evidence))


if __name__=='__main__':
    main()
