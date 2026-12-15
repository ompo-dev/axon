"""Digest directional relation candidates from Qwen weights.

No teacher forward, gradients or retained weight vectors. A small labelled
calibration set defines each relation type: this is NOT zero-shot extraction.
The source vocabulary for the queries is supplied (transductive candidate
extraction); withheld target strings are never used to predict their edges.
"""
import os
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
from urllib.request import urlopen
import numpy as np

spec=importlib.util.spec_from_file_location('weights',Path(__file__).with_name('audit-m1-weight-assimilation.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ROOT=Path('.axon-memory/m1-relational-digestion-20261214')
EXTENDED='--extended' in sys.argv
OUT=ROOT/'extended' if EXTENDED else ROOT if '--control' not in sys.argv else ROOT/'controlled'
URL='https://raw.githubusercontent.com/piskvorky/gensim/37f90ec121eb7cd401448a947e80953e0c53ccdc/gensim/test/test_data/questions-words.txt'

def emit(**v):print(json.dumps(v),flush=True)
def load():
    p=ROOT/'questions-words.txt'
    if not p.exists():
        with urlopen(URL,timeout=60) as r:b=r.read(603956)
        assert len(b)==603955
        with p.open('xb') as f:f.write(b)
    b=p.read_bytes();assert len(b)==603955 and hashlib.sha256(b).hexdigest()=='8c29b3332afc46f3fb8be04cb5297bf96f39aa7131272dff57869b4485b22a36';emit(event='source',sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
    groups={}
    for line in b.decode().splitlines():
        if line.startswith(':'):name=line[1:].strip();groups[name]=set()
        else:
            x,y,z,w=line.casefold().split();groups[name].update(((x,y),(z,w)))
    return {k:sorted(v) for k,v in groups.items()}

def top(s,k=5):
    idx=np.argpartition(-s,k-1,axis=1)[:,:k]
    return np.take_along_axis(idx,np.argsort(-np.take_along_axis(s,idx,axis=1),axis=1),axis=1)

def scores(e,source,fit,method):
    x=e[source];u=e[[i for i,j in fit]];v=e[[j for i,j in fit]];delta=(v-u).mean(0)
    if method=='neighbor':pred=x;prior=0.
    elif method=='offset':pred=a.normalize(x+delta);prior=0.
    elif method=='offset-type':pred=a.normalize(x+delta);prior=.4
    elif method=='offset-strong':pred=a.normalize(x+2*delta);prior=.15
    elif method=='offset-weak':pred=a.normalize(x+.5*delta);prior=.2
    elif method=='contrast':pred=a.normalize(x+delta);prior=.65
    elif method=='ridge':
        # Low-rank, identity-regularized local transformation. Closed form.
        pred=a.normalize(x+(x@u.T)@np.linalg.solve(u@u.T+.3*np.eye(len(u),dtype=np.float32),v-u));prior=0.
    elif method=='ridge-type':
        pred=a.normalize(x+(x@u.T)@np.linalg.solve(u@u.T+.3*np.eye(len(u),dtype=np.float32),v-u));prior=.4
    else:raise ValueError(method)
    s=pred@e.T
    if prior:s+=prior*(a.normalize(v.mean(0))@e.T)[None,:]
    if method=='contrast':s-=.35*(a.normalize(u.mean(0))@e.T)[None,:]
    s[np.arange(len(x)),source]=-np.inf
    return s

def variants(meta,rows,tensors,base,words):
    decoder=a.byte_decoder();indices=[];dest=[];word_ids={w:i for i,w in enumerate(words)}
    for j,t in enumerate(meta['tokenizer.ggml.tokens']):
        try:w=bytes(decoder[c] for c in t).decode('utf-8').strip().casefold()
        except (KeyError,UnicodeDecodeError):continue
        if w in word_ids:indices.append(j);dest.append(word_ids[w])
    out=np.zeros((len(words),1024),np.float32)
    for start in range(0,len(indices),4096):
        e=a.normalize(a.q8_rows(a.SOURCE,base,tensors['token_embd.weight'],indices[start:start+4096]));np.add.at(out,dest[start:start+4096],e)
    return a.normalize(out)

def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter()
    with a.SOURCE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.SHA
    meta,tensors,base=a.inspect(a.SOURCE);rows=a.word_rows(meta['tokenizer.ggml.tokens']);words=sorted(rows);idx={w:i for i,w in enumerate(words)}
    e=a.normalize(a.q8_rows(a.SOURCE,base,tensors['token_embd.weight'],[rows[w] for w in words]));groups=load()
    methods=['neighbor','offset','offset-type','ridge','ridge-type'];edges=[];test_receipts=[];summary=[]
    spaces={'original':e}
    if EXTENDED:
        v=variants(meta,rows,tensors,base,words);spaces['variants']=v;spaces['centered']=a.normalize(v-v.mean(0));methods+=['offset-strong','offset-weak','contrast']
    for name,pairs in groups.items():
        # Some Google families contain multiple valid targets per source.
        # Hold out whole source groups, and accept any listed valid target.
        pairs_by_source={}
        for x,y in pairs:
            if x in idx and y in idx:pairs_by_source.setdefault(idx[x],set()).add(idx[y])
        sources=sorted(pairs_by_source);random.Random(20261214).shuffle(sources)
        if len(sources)<12:emit(event='skip',relation=name,covered=len(sources),all_sources=len(set(x for x,y in pairs)));continue
        cut=min(12,max(4,len(sources)//3));nval=max(3,len(sources)//5)
        fitids=sources[:cut];valid=sources[cut:cut+nval];test=sources[cut+nval:]
        fit=[(i,j) for i in fitids for j in sorted(pairs_by_source[i])]
        def correct(ids,pred,k):return sum(any(int(x) in pairs_by_source[i] for x in row[:k]) for i,row in zip(ids,pred))
        selection=[]
        for space,matrix in spaces.items():
            for method in methods:
                v=top(scores(matrix,valid,fit,method));selection.append((correct(valid,v,1),correct(valid,v,5),space,method))
        _,_,space,chosen=max(selection,key=lambda x:(x[0],x[1],-list(spaces).index(x[2]),-methods.index(x[3])))
        # Controls share candidates and labelled calibration; test targets
        # are only inspected after the predicted edge payload is formed.
        pred=top(scores(spaces[space],test,fit,chosen));baseline=top(scores(e,test,fit,'neighbor'))
        # Pair permutation leaves a mean offset unchanged. Use unrelated
        # random vocabulary targets instead, with the same source and budget.
        rng=random.Random(20261214+len(summary));wrongfit=[(i,rng.randrange(len(words))) for i,j in fit] if '--control' in sys.argv or EXTENDED else [(i,fit[(k+1)%len(fit)][1]) for k,(i,j) in enumerate(fit)]
        null=top(scores(spaces[space],test,wrongfit,chosen))
        for i,row in zip(test,pred):edges.append([name,words[i],[words[int(j)] for j in row]])
        for i,row,b,n in zip(test,pred,baseline,null):
            test_receipts.append(dict(relation=name,source=words[i],expected=[words[j] for j in sorted(pairs_by_source[i])],predicted=[words[int(j)] for j in row],neighbor=[words[int(j)] for j in b],null=[words[int(j)] for j in n]))
        result=dict(event='relation',relation=name,total_sources=len(set(x for x,y in pairs)),covered=len(sources),fit=len(fitids),validation=len(valid),test=len(test),method=chosen,space=space,top1=correct(test,pred,1),top5=correct(test,pred,5),neighbor=correct(test,baseline,1),null=correct(test,null,1));summary.append(result);emit(**result)
    # Only candidate relations, no float, embedding, or accepted fact label.
    payload=json.dumps(dict(source_sha=a.SHA,edges=edges),ensure_ascii=False,separators=(',',':')).encode('utf-8')
    (OUT/'relations.json').write_bytes(payload);del e
    (OUT/'records.json').write_text(json.dumps(test_receipts,ensure_ascii=False,indent=2),encoding='utf-8')
    emit(event='completed',words=len(words),relations=len(summary),test=sum(r['test'] for r in summary),top1=sum(r['top1'] for r in summary),top5=sum(r['top5'] for r in summary),neighbor=sum(r['neighbor'] for r in summary),null=sum(r['null'] for r in summary),artifact_bytes=len(payload),artifact_sha=hashlib.sha256(payload).hexdigest(),seconds=time.perf_counter()-start)

if __name__=='__main__':main()
