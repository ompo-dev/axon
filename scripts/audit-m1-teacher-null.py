"""Post-hoc null controls for the consumed behavioral distillation campaign."""
import hashlib,importlib.util,json
from pathlib import Path
import numpy as np
s=importlib.util.spec_from_file_location('decisions',Path(__file__).with_name('audit-m1-teacher-decisions.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
def main():
    out=a.ROOT/'null-controls.json';assert not out.exists();rows=json.loads((a.ROOT/'campaign-calibrated.json').read_bytes())['records'];train=[r for r in rows if r['split']=='train'];test=[r for r in rows if r['split']=='test'];x=np.stack([a.features(r) for r in train]);z=np.stack([a.features(r) for r in test]);y=np.array([r['teacher'] for r in train]);truth=np.array([r['gold'] for r in test]);reg=np.linalg.solve(x.T@x+np.eye(x.shape[1])*.1,x.T)
    score=lambda labels:int(np.count_nonzero((z@reg@labels>=.5)==truth))
    rng=np.random.default_rng(71513);permuted=np.array([score(rng.permutation(y)) for _ in range(1024)]);observed=score(y);gold=score(np.array([r['gold'] for r in train]));result=dict(observed=observed,gold_supervision=gold,majority=max(int(truth.sum()),len(truth)-int(truth.sum())),permutations=len(permuted),median=float(np.median(permuted)),p95=float(np.quantile(permuted,.95)),maximum=int(permuted.max()),at_least_observed=int((permuted>=observed).sum()),teacher_positive=int(y.sum()),student_teacher_agreement=sum(r['student']==r['teacher'] for r in test));out.write_text(json.dumps(result,separators=(',',':')),encoding='utf8');print(json.dumps(result),flush=True);print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
