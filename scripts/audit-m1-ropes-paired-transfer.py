"""Paired transfer controls and cluster bootstrap over the consumed holdout.

No parameter updates. Quantify domain learning versus the frozen CoQA models
on the *same* questions; resample backgrounds rather than treating all related
questions as independent. This is a retrospective diagnostic, not a reserve.
"""
import importlib.util,json,random,statistics,sys
from collections import defaultdict
from pathlib import Path
s=importlib.util.spec_from_file_location('domain',Path(__file__).with_name('audit-m1-ropes-domain-learning.py'));d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
ROOT=d.ROOT;OUT=ROOT/'paired-transfer-v1';a=d.a.a
def main():
    OUT.mkdir();sys.path.insert(0,str(d.a.SOURCE/'.axon-memory/m1-grounded-language-20261211/arrow-cpu'));import pyarrow.parquet as pq
    manifest=json.loads((ROOT/'frozen.json').read_bytes());previous=json.loads((ROOT/'results.json').read_bytes());hold=set(manifest['test_ids']);path=ROOT/'train.parquet';assert a.digest(path)==d.SHA;by_id={r['id']:r for r in pq.read_table(path).to_pylist() if r['id'] in hold};rows=[d.row(by_id[r['id']],'full') for r in previous['records']['full']];assert len(rows)==len(hold)==1024
    records={k:v for k,v in previous['records'].items() if k!='shuffled_background'};report=dict(previous['report']);frozen=d.a.ROOT;old=json.loads((frozen/'frozen.json').read_bytes())
    for mode in ('anchored','averaged'):
        model=frozen/(mode+'.axsr');assert a.digest(model)==old['models'][mode]['sha256'];name='coqa-'+mode;rs,m=d.evaluate(name,rows,model);records[name]=rs;report[name]=m;d.a.emit(event='transfer',mode=name,**m)
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['story']].append(i)
    def paired(base):
        a0=records['full'];b=records[base];assert all(x['id']==y['id'] for x,y in zip(a0,b));diff=[(sum(a0[i]['exact']-b[i]['exact'] for i in ids),sum(a0[i]['f1']-b[i]['f1'] for i in ids),len(ids)) for ids in groups.values()];rng=random.Random(821931);em=[];f1=[]
        for _ in range(10000):
            sample=rng.choices(diff,k=len(diff));n=sum(x[2] for x in sample);em.append(sum(x[0] for x in sample)/n);f1.append(sum(x[1] for x in sample)/n)
        em.sort();f1.sort();return dict(wins=sum(x['exact'] and not y['exact'] for x,y in zip(a0,b)),losses=sum(y['exact'] and not x['exact'] for x,y in zip(a0,b)),em_delta_ci95=[em[250],em[9749]],f1_delta_ci95=[f1[250],f1[9749]],groups=len(groups))
    comparisons={m:paired(m) for m in ('situation','question','coqa-anchored','coqa-averaged')};d.a.emit(event='paired',comparisons=comparisons);d.a.emit(event='complete',sha256=a.save(OUT/'results.json',dict(report=report,comparisons=comparisons,records=records)))
if __name__=='__main__':main()
