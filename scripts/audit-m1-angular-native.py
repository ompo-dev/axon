"""Native parity against frozen signatures, with no teacher weights loaded."""
import hashlib,json,math,re,statistics,struct,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT=Path('.axon-memory/m1-angular-digestion-v1')
EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/angular_tissue_probe.exe'

def main():
    out=ROOT/'native.json';assert not out.exists()
    b=(ROOT/'semantic.axsg').read_bytes();assert hashlib.sha256(b).hexdigest()=='f8bd8e234e6563599db92d977179c23521251be8cba0fb93bf83c03c6b6c0487';assert b[:8]==b'AXSG0001'
    n,=struct.unpack_from('<H',b,40);pos=42;words={}
    for _ in range(n):
        m=b[pos];pos+=1;w=b[pos:pos+m].decode();pos+=m;words[w]=np.unpackbits(np.frombuffer(b[pos:pos+64],dtype=np.uint8),bitorder='little').astype(np.int16)*2-1;pos+=64
    assert pos==len(b);del b
    ref=json.loads((ROOT/'evaluation.json').read_bytes());p=subprocess.Popen([str(EXE),str((ROOT/'semantic.axsg').resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
    timings=[];pairs=sentences=0;max_error=0.;scores=[]
    def ask(op,a,b):
        start=time.perf_counter_ns();p.stdin.write(json.dumps(dict(op=op,left=a,right=b),ensure_ascii=False)+'\n');p.stdin.flush();v=json.loads(p.stdout.readline());timings.append((time.perf_counter_ns()-start)/1000);return v
    def compose(s):
        # Same Unicode alphabetic splitting as Rust, not a BPE tokenizer.
        runs=re.findall(r'[^\W\d_]+',s.lower());v=[words[w] for w in runs if w in words];return np.sum(v,axis=0,dtype=np.int64) if v else None
    try:
        assert p.stdout.readline().strip()==f'READY\t{n}'
        for r in ref['word_pairs']:
            assert ask('word',r['left'],r['right'])['distance']==r['distance'];pairs+=1
        sys.path.insert(0,str(Path('.axon-memory/m1-grounded-language-20261211/arrow-cpu').resolve()));import pyarrow.parquet as pq
        for r in pq.read_table(ROOT/'stsb-validation.parquet').to_pylist():
            a,b=compose(r['sentence1']),compose(r['sentence2']);assert a is not None and b is not None
            expected=float(a@b)/(math.sqrt(float(a@a)*float(b@b)))
            got=ask('sentence',r['sentence1'],r['sentence2'])['similarity'];err=abs(got-expected);assert err<1e-12;max_error=max(max_error,err);sentences+=1;scores.append((r['label'],got))
        assert ask('word','unseenqxz','unseenqxz')['distance'] is None
    finally:
        p.stdin.write('{"op":"exit"}\n');p.stdin.flush();p.wait(timeout=10);assert p.returncode==0,p.stderr.read()
    z=np.array(scores);summary=dict(words=n,word_parity=pairs,sentence_parity=sentences,max_error=max_error,stsb=float(spearmanr(z[:,0],z[:,1]).statistic),median_ipc_us=statistics.median(timings),p95_ipc_us=sorted(timings)[int(.95*len(timings))])
    with out.open('x',encoding='utf8') as f:json.dump(summary,f)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
