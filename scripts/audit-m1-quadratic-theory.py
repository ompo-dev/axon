"""Independent algebraic check and noise bounds for the active design.

For clean degree <=2, the 137 evaluations uniquely determine all coefficients.
This script checks the interpolation identity against an independent monomial
oracle. Probability calculations assume fresh independent Bernoulli flips.
"""
from math import comb
from random import Random
import json
import numpy as np

def main():
    points=[0]+[1<<i for i in range(16)]+[(1<<i)|(1<<j) for i in range(16) for j in range(i+1,16)]
    assert len(points)==137 and len(set(points))==137
    x=np.arange(65536,dtype=np.uint16)
    rng=Random(61872311);tested=0
    for _ in range(32):
        coefficients=[rng.randrange(2) for p in points]
        oracle=np.zeros(x.shape,dtype=np.uint8)
        for p,c in zip(points,coefficients):
            if c:oracle^=(x&p==p).astype(np.uint8)
        recovered=[int(oracle[p]) for p in points]
        for k,p in enumerate(points):
            if p.bit_count()==2:
                a=p&-p;b=p^a;recovered[k]^=int(oracle[a])^int(oracle[b])^int(oracle[0])
            elif p:recovered[k]^=int(oracle[0])
        assert recovered==coefficients
        reconstructed=np.zeros(x.shape,dtype=np.uint8)
        for p,c in zip(points,recovered):
            if c:reconstructed^=(x&p==p).astype(np.uint8)
        assert np.array_equal(oracle,reconstructed);tested+=len(x)
    print(json.dumps(dict(event='algebra',worlds=32,coefficients=137,exhaustive_checks=tested,min_distance=16384)))
    for p in (0,.02,.05,.1):
        q=sum(comb(9,k)*p**k*(1-p)**(9-k) for k in range(5,10))
        expected=sum(k*comb(k-1,4)*((1-p)**5*p**(k-5)+p**5*(1-p)**(k-5)) for k in range(5,10))
        cubic=p+(1-2*p)/8
        for validation,limit in ((256,23),(512,46),(768,69)):
            accept=sum(comb(validation,k)*cubic**k*(1-cubic)**(validation-k) for k in range(limit+1))
            reject=sum(comb(validation,k)*p**k*(1-p)**(validation-k) for k in range(limit+1,validation+1))
            print(json.dumps(dict(event='noise_bound',noise=p,majority_error=q,union_bound=min(1,137*q),expected_early_stop_repeats=expected,validation=validation,max_errors=limit,cubic_accept_probability=accept,exact_reject_probability=reject)))
if __name__=='__main__':main()
