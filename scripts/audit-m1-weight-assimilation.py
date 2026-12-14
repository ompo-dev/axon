"""Direct GGUF weight assimilation, without running a teacher or training a network.

Import boundary uses the teacher's vocabulary metadata to interpret embedding
rows. The resulting AXON sensory table uses character fields, not BPE IDs.
No labeled examples enter the transferred table. Validation selects a mix;
Pira is an already consumed diagnostic, not an independent benchmark.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import hashlib
import json
import re
import struct
import time
from pathlib import Path
import numpy as np

ROOT=Path('.axon-memory/m1-weight-assimilation-20261214')
SOURCE=Path('.axon-memory/m1-llm-control-20261214/Qwen3-0.6B-Q8_0.gguf')
DATA=Path('.axon-memory/m1-grounded-language-20261211')
SHA='9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
SOURCES={'validation':'f6cf524ce76572086a7a540810326a69d0fa633a236191eb309342893304ef24','test':'29013cdc302139e18f0610d549321b203b1cb01bf901e90f796a24bb58d78841'}
BINS=4096;DIM=64

def emit(**v):print(json.dumps(v),flush=True)

def inspect(path):
    # GGUF v3 little-endian. Only official pinned local input is admitted.
    sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    with path.open('rb') as f:
        def read(n):
            if n>32*1024*1024:raise ValueError('metadata budget')
            b=f.read(n)
            if len(b)!=n:raise ValueError('truncated')
            return b
        def u32():return struct.unpack('<I',read(4))[0]
        def u64():return struct.unpack('<Q',read(8))[0]
        def string():return read(u64()).decode('utf-8')
        def value(t,keep=False):
            if t==8:return string()
            if t==9:
                kind=u32();n=u64()
                if n>2_000_000:raise ValueError('array budget')
                if kind==8:return [string() for _ in range(n)] if keep else [string() for _ in range(n)] and None
                if kind not in sizes:raise ValueError('array type')
                read(n*sizes[kind]);return None
            b=read(sizes[t]);return struct.unpack('<I',b)[0] if t==4 else None
        if read(4)!=b'GGUF' or u32()!=3:raise ValueError('GGUF version')
        nt,nk=u64(),u64()
        if nt>4096 or nk>4096:raise ValueError('header budget')
        meta={}
        for _ in range(nk):
            k=string();v=value(u32(),k=='tokenizer.ggml.tokens')
            if k in ('tokenizer.ggml.tokens','general.alignment','general.architecture'):meta[k]=v
        tensors={}
        for _ in range(nt):
            k=string();n=u32()
            if not 1<=n<=4:raise ValueError('tensor rank')
            shape=tuple(u64() for _ in range(n));t=u32();off=u64();tensors[k]=(shape,t,off)
        alignment=meta.get('general.alignment',32);assert 1<=alignment<=4096
        base=(f.tell()+alignment-1)//alignment*alignment
    return meta,tensors,base

def byte_decoder():
    # GPT-2 byte alphabet used by the teacher vocabulary, ONLY during import.
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs.copy();n=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+n);n+=1
    return {chr(c):b for b,c in zip(bs,cs)}

def word_rows(tokens):
    decoder=byte_decoder();rows={}
    for i,t in enumerate(tokens):
        try:s=bytes(decoder[c] for c in t).decode('utf-8').strip().casefold()
        except (KeyError,UnicodeDecodeError):continue
        if 3<=len(s)<=40 and s.isalpha() and all(ord(c)<0x250 for c in s):rows.setdefault(s,i)
    return rows

def q8_rows(path,base,tensor,indices):
    shape,t,off=tensor;assert t==8 and len(shape)==2 and shape[0]%32==0
    d,n=shape;assert max(indices)<n
    block=np.dtype([('scale','<f2'),('q','i1',(32,))]);stride=d//32
    assert base+off+n*stride*34<=path.stat().st_size
    mm=np.memmap(path,dtype=block,mode='r',offset=base+off,shape=(n,stride))
    raw=mm[indices];out=(raw['q'].astype(np.float32)*raw['scale'].astype(np.float32)[...,None]).reshape(len(indices),d)
    assert np.isfinite(out).all()
    return out

def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def fields(s):
    s='^'+s+'$'
    return set(int.from_bytes(hashlib.blake2s(s[j:j+n].encode(),digest_size=4).digest(),'little')%BINS for n in (3,4,5) for j in range(len(s)-n+1))

def text_fields(s):
    return sorted(set().union(*(fields(w) for w in re.findall(r'[^\W\d_]+',s.casefold()) if len(w)>=3)))

def make_table(words,projected):
    table=np.zeros((BINS,DIM),np.float32);count=np.zeros(BINS,np.uint32)
    for word,v in zip(words,projected):
        ids=list(fields(word));table[ids]+=v;count[ids]+=1
    table=normalize(table);scale=np.maximum(np.max(np.abs(table),axis=1)/127,1e-8).astype(np.float32)
    return np.rint(table/scale[:,None]).clip(-127,127).astype(np.int8),scale

def embed(texts,table,scale):
    return normalize(np.array([(table[k].astype(np.float32)*scale[k,None]).sum(0) for s in texts if (k:=np.array(text_fields(s),dtype=int)) is not None]))

def load(split):
    p=DATA/f'pira-{split}.csv';assert hashlib.sha256(p.read_bytes()).hexdigest()==SOURCES[split]
    with p.open(encoding='utf-8-sig',newline='') as f:return [(r['question_pt_origin'],r['question_pt_paraphase']) for r in csv.DictReader(f) if all(r[k].strip() for k in ('question_pt_origin','question_pt_paraphase','answer_pt_origin'))]

def stats(s):
    r=(np.argsort(-s,axis=1,kind='stable')==np.arange(len(s))[:,None]).argmax(1)+1
    return dict(n=len(r),top1=int((r==1).sum()),mrr=float((1/r).mean()))

def lexical(rows):
    a,b=zip(*rows);x=np.zeros((len(a),BINS),np.float32);y=x.copy()
    for matrix,texts in [(x,a),(y,b)]:
        for j,s in enumerate(texts):matrix[j,text_fields(s)]=1
    return normalize(y)@normalize(x).T

def main():
    ROOT.mkdir(exist_ok=False);t=time.perf_counter()
    with SOURCE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    meta,tensors,base=inspect(SOURCE);rows=word_rows(meta['tokenizer.ggml.tokens']);words=sorted(rows);indices=[rows[w] for w in words]
    tensor=tensors['token_embd.weight'];emit(event='weights',architecture=meta.get('general.architecture'),tensor=tensor,words=len(words),source_bytes=SOURCE.stat().st_size,source_sha=SHA,tensors=len(tensors))
    rng=np.random.default_rng(20261214);weights=q8_rows(SOURCE,base,tensor,indices);weights=normalize(weights);projection=rng.choice(np.array([-1.,1.],np.float32),size=(weights.shape[1],DIM))/np.sqrt(DIM)
    vectors=normalize((weights@projection).astype(np.float32));del weights
    models={'direct':make_table(words,vectors),'shuffled':make_table(words,vectors[rng.permutation(len(words))])}
    val,test=load('validation'),load('test');baseline=[lexical(val),lexical(test)]
    emit(event='lexical',validation=stats(baseline[0]),test=stats(baseline[1]))
    for name,(table,scale) in models.items():
        matrices=[]
        for a,b in (zip(*val),zip(*test)):
            matrices.append(embed(b,table,scale)@embed(a,table,scale).T)
        mix=max((0.,.1,.2,.3,.4,.5,.75,1.),key=lambda k:stats((1-k)*baseline[0]+k*matrices[0])['mrr'])
        emit(event='result',method=name,validation=stats(matrices[0]),test=stats(matrices[1]),mix=mix,mixed_validation=stats((1-mix)*baseline[0]+mix*matrices[0]),mixed_test=stats((1-mix)*baseline[1]+mix*matrices[1]),payload_bytes=table.nbytes+scale.nbytes)
        if name=='direct':
            out=ROOT/'direct.npz';np.savez_compressed(out,table=table,scale=scale,mix=np.float32(mix))
            emit(event='saved',bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    emit(event='completed',seconds=time.perf_counter()-t)

if __name__=='__main__':main()
