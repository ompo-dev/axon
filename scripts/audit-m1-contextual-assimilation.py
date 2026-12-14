"""Distill actual Qwen forward representations into an independent compact map.

No teacher execution in student inference. SICK already consumed for other
tasks; this is a sentence-disjoint functional transfer diagnostic. Fit on
TRAIN strings only, teacher targets only, no entailment labels. Evaluate
held-out TEST sentence vectors and paired semantic relatedness separately.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import csv,hashlib,io,json,random,re,socket,statistics,struct,subprocess,time,zipfile
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import urllib.request
ROOT=Path('.axon-memory/m1-contextual-assimilation-v1')
SOURCE=Path('.axon-memory/m1-llm-control-20261214')
SHA='9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
BINS=2048;DIM=64

def feature(s):
    # ASCII tokens and adjacent word pairs; FNV-1a is portable to Rust.
    words=re.findall('[a-z0-9]+',s.lower());v=np.zeros(BINS,np.float32)
    for terms in (words,[a+' '+b for a,b in zip(words,words[1:])]):
        for term in terms:
            h=2166136261
            for b in term.encode('ascii'):h=((h^b)*16777619)&0xffffffff
            v[h%BINS]+=1 if h&0x80000000 else -1
    return v/max(float(np.linalg.norm(v)),1.)

def request(port,path,body=None):
    req=urllib.request.Request(f'http://127.0.0.1:{port}/{path}',data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=120) as r:return json.load(r)

def rows():
    b=Path('.axon-memory/m1-entailment-v1/SICK.zip').read_bytes();assert hashlib.sha256(b).hexdigest()=='da272af924399fc2de4889ed55383e38822c10d16c4a949a89d597d09a0b7912'
    with zipfile.ZipFile(io.BytesIO(b)) as z:r=list(csv.DictReader(io.StringIO(z.read('SICK.txt').decode()),delimiter='\t'))
    train=sorted({x[k] for x in r if x['SemEval_set']=='TRAIN' for k in ('sentence_A','sentence_B')});seen=set(train);rng=random.Random(717431);rng.shuffle(train)
    test=[x for x in r if x['SemEval_set']=='TEST' and x['sentence_A'] not in seen and x['sentence_B'] not in seen];rng.shuffle(test);test=test[:256]
    evaluation=sorted({x[k] for x in test for k in ('sentence_A','sentence_B')});return train[:1536],evaluation,test

def teacher(texts):
    path=ROOT/'teacher.npz'
    if path.exists():
        old=np.load(path,allow_pickle=False);assert old['texts'].tolist()==texts;return old['vectors']
    weights=SOURCE/'Qwen3-0.6B-Q8_0.gguf'
    with weights.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    exe=next((SOURCE/'llama').rglob('llama-server.exe'));v=[]
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    with (ROOT/'teacher.log').open('x',encoding='utf8') as log:
        p=subprocess.Popen([str(exe.resolve()),'-m',str(weights.resolve()),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','4','-tb','4','-c','2048','-np','1','--embedding','--pooling','last'],stdout=log,stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('teacher exited')
                try:
                    if request(port,'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.25)
            else:raise RuntimeError('health timeout')
            start=time.perf_counter()
            for i in range(0,len(texts),16):
                batch=texts[i:i+16];r=request(port,'v1/embeddings',{'input':batch});data=sorted(r['data'],key=lambda x:x['index']);assert len(data)==len(batch);v.extend(x['embedding'] for x in data)
                if i%256==0:print('teacher',i+len(batch),'/',len(texts),'seconds',round(time.perf_counter()-start,2),flush=True)
        finally:p.terminate();p.wait(timeout=15)
    v=np.asarray(v,np.float32);assert v.shape==(len(texts),1024) and np.isfinite(v).all();np.savez_compressed(path,texts=np.asarray(texts),vectors=v);return v

def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)

def main():
    ROOT.mkdir(exist_ok=True);out=ROOT/'campaign.json';assert not out.exists();train,test,pairs=rows();print('train',len(train),'test sentences',len(test),'pairs',len(pairs),flush=True);assert set(train).isdisjoint(test)
    alltext=train+test;v=teacher(alltext);n=len(train);x=np.stack([feature(s) for s in alltext]);mean=v[:n].mean(0);centered=v-mean
    # Learn teacher subspace from train only. Ridge regression in hashed
    # feature space; fixed lambda, no evaluation-based hyperparameter search.
    _,_,vh=np.linalg.svd(centered[:n],full_matrices=False);basis=vh[:DIM].T;target=centered@basis
    t=time.perf_counter();gram=x[:n]@x[:n].T;gram.flat[::n+1]+=.5;w=x[:n].T@np.linalg.solve(gram,target[:n]);scale=float(np.max(np.abs(w))/127);q=np.rint(w/scale).clip(-127,127).astype(np.int8);pred=x@(q.astype(np.float32)*scale);seconds=time.perf_counter()-t
    # Artifact holds only student weights. No teacher activations/strings.
    path=ROOT/'student.axct';assert not path.exists();path.write_bytes(b'AXCT0001'+bytes.fromhex(SHA)+struct.pack('<HHf',BINS,DIM,scale)+q.tobytes())
    ids={s:n+i for i,s in enumerate(test)};a=np.array([ids[r['sentence_A']] for r in pairs]);b=np.array([ids[r['sentence_B']] for r in pairs]);gold=np.array([float(r['relatedness_score']) for r in pairs]);
    def cos(z):z=norm(z);return (z[a]*z[b]).sum(1)
    teach=cos(target);student=cos(pred);baseline=cos(x);full=cos(centered);alignment=float((norm(pred[n:])*norm(target[n:])).sum(1).mean());
    records=[dict(a=r['sentence_A'],b=r['sentence_B'],teacher=float(teach[i]),student=float(student[i]),gold=float(gold[i])) for i,r in enumerate(pairs)]
    summary=dict(train=n,test_sentences=len(test),pairs=len(pairs),artifact_bytes=path.stat().st_size,artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),fit_seconds=seconds,alignment=alignment,teacher_full_gold=float(spearmanr(full,gold).statistic),teacher_projected_gold=float(spearmanr(teach,gold).statistic),student_gold=float(spearmanr(student,gold).statistic),lexical_gold=float(spearmanr(baseline,gold).statistic),student_teacher=float(spearmanr(student,teach).statistic),lexical_teacher=float(spearmanr(baseline,teach).statistic))
    print(json.dumps(summary),flush=True);out.write_text(json.dumps(dict(summary=summary,records=records),separators=(',',':')),encoding='utf8');print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
