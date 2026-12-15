"""Frozen student on a separate STS12 dataset, no further fitting.

Exclude any exact normalized sentence overlap with SICK (all splits) and
the previously consumed STS-B validation. This does not rule out pretraining
overlap in the original teacher or all other historical AXON datasets.
"""
import csv,gzip,hashlib,importlib.util,io,json,re,statistics,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
s=importlib.util.spec_from_file_location('transfer',Path(__file__).with_name('audit-m1-contextual-assimilation.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT;EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/contextual_tissue_probe.exe'
def normalized(s):return ' '.join(re.findall(r'[a-z0-9]+',s.lower()))
def main():
    out=ROOT/'external-sts12.json';assert not out.exists();b=(ROOT/'sts12-test.jsonl.gz').read_bytes();assert hashlib.sha256(b).hexdigest()=='948c9e948049722ea0772c5594d9e9d8f9bdae517bda705375f19f1876a0387a';rows=[json.loads(s) for s in gzip.decompress(b).splitlines()];assert len(rows)==3108
    src=Path('.axon-memory/m1-entailment-v1/SICK.zip').read_bytes();assert hashlib.sha256(src).hexdigest()=='da272af924399fc2de4889ed55383e38822c10d16c4a949a89d597d09a0b7912'
    with zipfile.ZipFile(io.BytesIO(src)) as z:sick=list(csv.DictReader(io.StringIO(z.read('SICK.txt').decode()),delimiter='\t'))
    seen={normalized(r[k]) for r in sick for k in ('sentence_A','sentence_B')}
    sys.path.insert(0,str(Path('.axon-memory/m1-grounded-language-20261211/arrow-cpu').resolve()));import pyarrow.parquet as pq
    st=Path('.axon-memory/m1-angular-digestion-v1/stsb-validation.parquet');assert hashlib.sha256(st.read_bytes()).hexdigest()=='152de7cf1fa34ee4df1c243bd209b02ade21a1d5c4fb3b7da5240f78e4000aa9';seen.update(normalized(r[k]) for r in pq.read_table(st).to_pylist() for k in ('sentence1','sentence2'))
    campaign=json.loads((ROOT/'campaign.json').read_bytes());model=ROOT/'student.axct';assert hashlib.sha256(model.read_bytes()).hexdigest()==campaign['summary']['artifact_sha256']
    p=subprocess.Popen([str(EXE),str(model.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1);records=[];times=[];excluded=0;refused=0
    try:
        assert p.stdout.readline().strip()=='READY'
        for r in rows:
            x,y=r['sentence1'],r['sentence2']
            if normalized(x) in seen or normalized(y) in seen:excluded+=1;continue
            start=time.perf_counter_ns();p.stdin.write(json.dumps([x,y])+'\n');p.stdin.flush();v=json.loads(p.stdout.readline());times.append((time.perf_counter_ns()-start)/1000)
            if v is None:refused+=1;continue
            fx,fy=a.feature(x),a.feature(y);lexical=float(fx@fy);records.append(dict(a=x,b=y,gold=r['score'],student=v,lexical=lexical))
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
        assert p.returncode==0,p.stderr.read()
    gold=[r['gold'] for r in records];result=dict(total=len(rows),excluded=excluded,refused=refused,n=len(records),student=float(spearmanr([r['student'] for r in records],gold).statistic),lexical=float(spearmanr([r['lexical'] for r in records],gold).statistic),median_us=statistics.median(times));print(json.dumps(result),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(summary=result,records=records),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
