"""Fixed 512-bit angular signatures of Qwen embeddings; no forward pass.

Only strings and signs survive. Evaluate independent MEN-dev pairs and
STS-B validation, with identical lexical coverage for each representation.
The dense original is an offline control, not a runtime dependency.
"""
import hashlib,importlib.util,json,re,struct,sys,time
from pathlib import Path
from collections import Counter
from urllib.request import urlopen
import numpy as np
from scipy.stats import spearmanr

s=importlib.util.spec_from_file_location('tissue',Path(__file__).with_name('audit-m1-relational-tissue.py'))
t=importlib.util.module_from_spec(s);s.loader.exec_module(t);a=t.a
ROOT=Path('.axon-memory/m1-angular-digestion-v1')
MENREV='4e8c1d740ef859b1f03cf61032422dac93ed0c5f'


def fetch(name,url,size,digest,git=False):
    path=ROOT/name
    if path.exists():b=path.read_bytes()
    else:
        with urlopen(url,timeout=30) as f:b=f.read(size+1)
    assert len(b)==size
    assert (hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest() if git else hashlib.sha256(b).hexdigest())==digest
    if not path.exists():path.write_bytes(b)
    return path


def main():
    ROOT.mkdir(exist_ok=False);start=time.perf_counter()
    with a.SOURCE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.SHA
    meta,ts,base=a.inspect(a.SOURCE);words,prior=t.restore();rows=a.word_rows(meta['tokenizer.ggml.tokens']);ids={w:i for i,w in enumerate(words)}
    e=a.normalize(a.q8_rows(a.SOURCE,base,ts['token_embd.weight'],[rows[w] for w in words]));rng=np.random.default_rng(517431)
    planes=rng.standard_normal((e.shape[1],512),dtype=np.float32)
    codes=np.concatenate([np.packbits(e[i:i+256]@planes>=0,axis=1,bitorder='little') for i in range(0,len(e),256)]);del planes
    path=ROOT/'semantic.axsg'
    with path.open('xb') as f:
        f.write(b'AXSG0001'+bytes.fromhex(a.SHA)+struct.pack('<H',len(words)))
        for w,row in zip(words,codes):b=w.encode();f.write(bytes([len(b)])+b+row.tobytes())
    print(json.dumps(dict(event='frozen',words=len(words),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seconds=time.perf_counter()-start)),flush=True)
    signs=np.unpackbits(codes,axis=1,bitorder='little').astype(np.int16)*2-1
    men=fetch('men-dev.json','https://raw.githubusercontent.com/andrefs/punuy-datasets/'+MENREV+'/profiles/men3000/dev.part.json',143810,'f945ad190aeab9a88c90641b8faf4d598b7a0e4a',True)
    past=json.loads(Path('.axon-memory/m1-all-layer-digestion-v1/men-test.json').read_bytes());seen={tuple(sorted((r['term1'].casefold(),r['term2'].casefold()))) for r in past}
    data=json.loads(men.read_bytes());pairs=[r for r in data if tuple(sorted((r['term1'].casefold(),r['term2'].casefold()))) not in seen];assert len(data)==2000
    result=[];native=[]
    for r in pairs:
        x,y=r['term1'].casefold(),r['term2'].casefold()
        if x not in ids or y not in ids:continue
        i,j=ids[x],ids[y];h=int(np.count_nonzero(signs[i]!=signs[j]));result.append((r['value'],len(set(prior[i])&set(prior[j]))/32,1-h/512,float(e[i]@e[j])));native.append(dict(left=x,right=y,distance=h))
    z=np.array(result);men_stats=dict(n=len(z),total=len(pairs),excluded=len(data)-len(pairs),prior=float(spearmanr(z[:,0],z[:,1]).statistic),binary=float(spearmanr(z[:,0],z[:,2]).statistic),original=float(spearmanr(z[:,0],z[:,3]).statistic));print(json.dumps(dict(event='men',**men_stats)),flush=True)
    st=fetch('stsb-validation.parquet','https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/stsb/validation-00000-of-00001.parquet',150622,'152de7cf1fa34ee4df1c243bd209b02ade21a1d5c4fb3b7da5240f78e4000aa9')
    sys.path.insert(0,str(Path('.axon-memory/m1-grounded-language-20261211/arrow-cpu').resolve()));import pyarrow.parquet as pq
    def words_of(s):return re.findall(r'[^\W\d_]+',s.lower())
    def cos(x,y):return float(x@y/max(np.linalg.norm(x)*np.linalg.norm(y),1e-8))
    def rep(s):
        allw=words_of(s);w=[ids[v] for v in allw if v in ids];return w,allw
    out=[];total=0
    for r in pq.read_table(st).to_pylist():
        total+=1;x,wx=rep(r['sentence1']);y,wy=rep(r['sentence2'])
        if not x or not y:continue
        p=np.bincount(prior[x].ravel(),minlength=2048).astype(float);q=np.bincount(prior[y].ravel(),minlength=2048).astype(float)
        b=signs[x].sum(0).astype(float);c=signs[y].sum(0).astype(float)
        lex=len(set(wx)&set(wy))/max(1,len(set(wx)|set(wy)))
        out.append((r['label'],lex,cos(p,q),cos(b,c),cos(e[x].sum(0),e[y].sum(0))))
    z=np.array(out);sts=dict(n=len(z),total=total,**{k:float(spearmanr(z[:,0],z[:,i+1]).statistic) for i,k in enumerate(('lexical','prior','binary','original'))});print(json.dumps(dict(event='stsb',**sts)),flush=True)
    with (ROOT/'evaluation.json').open('x',encoding='utf8') as f:json.dump(dict(men=men_stats,stsb=sts,word_pairs=native),f,separators=(',',':'))


if __name__=='__main__':main()
