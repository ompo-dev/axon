"""Compact AXON associative language inference, independent of PyTorch."""
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
import numpy as np

BINS=8192;DIM=64

def features(text):
    words=re.findall(r'[^\W_]+',text.casefold(),re.UNICODE)[:80];out=Counter('w:'+w for w in words)
    out.update('b:'+a+' '+b for a,b in zip(words,words[1:]))
    for w in words:
        w='^'+w+'$';out.update('c:'+w[j:j+n] for n in (3,4) for j in range(len(w)-n+1))
    h=Counter()
    for k,v in out.items():h[1+int.from_bytes(hashlib.blake2s(k.encode(),digest_size=4).digest(),'little')%(BINS-1)]+=v
    return h


def encode(texts,idf):
    rows=[]
    for text in texts:
        f=features(text);keys=np.array(list(f),np.int64);weights=np.array([min(3,f[k])*idf[k] for k in keys],np.float32);weights/=max(float(np.linalg.norm(weights)),1e-8);rows.append((keys,weights))
    return rows


def lexical(rows):
    from scipy.sparse import csr_matrix
    ids=[];data=[];ptr=[0]
    for k,w in rows:ids.extend(k);data.extend(w);ptr.append(len(ids))
    return csr_matrix((data,ids,ptr),shape=(len(rows),BINS),dtype=np.float32)

class Memory:
    """Read-only learned encoder and bounded editable question/answer memory.

    A matched answer is an observation supplied by a source, not a verified fact.
    Snapshots are single-writer; callers must not share a writable bank across processes.
    """
    def __init__(self,model_path,bank_path):
        if Path(model_path).stat().st_size>3_000_000:raise ValueError('model budget')
        with np.load(model_path,allow_pickle=False) as z:
            self.emb=z['emb'];self.scale=z['scale'];self.out=z['out'];self.idf=z['idf'];self.mix=float(z['mix']);self.threshold=float(z['threshold']);self.margin=float(z['margin']) if 'margin' in z.files else 0.
        if self.emb.shape!=(BINS,DIM) or self.emb.dtype!=np.int8 or self.scale.shape!=(BINS,) or self.out.shape!=(DIM,DIM) or self.idf.shape!=(BINS,):raise ValueError('model shape')
        if not all(np.isfinite(v).all() for v in (self.scale,self.out,self.idf,self.mix,self.threshold,self.margin)) or not (0<=self.mix<=1 and 0<=self.threshold<=1 and 0<=self.margin<=1) or np.any(self.scale<=0):raise ValueError('invalid model')
        self.path=Path(bank_path);self.bank=[]
        if self.path.exists():
            if self.path.stat().st_size>8_000_000:raise ValueError('bank budget')
            self.bank=json.loads(self.path.read_text(encoding='utf-8'))
        self.validate(self.bank);self.rebuild()
    @staticmethod
    def validate(rows):
        if not isinstance(rows,list) or len(rows)>4096:raise ValueError('bank capacity')
        ids=set()
        for r in rows:
            if not isinstance(r,dict) or set(r)!={'question','answer','source'}:raise ValueError('record shape')
            for k,n in [('question',2048),('answer',16384),('source',256)]:
                if not isinstance(r[k],str) or not r[k].strip() or len(r[k].encode())>n:raise ValueError('record bounds')
            if r['source'] in ids:raise ValueError('duplicate source')
            ids.add(r['source'])
    def embed(self,rows):
        # Only accessed embedding rows are expanded; the full table stays int8.
        v=np.array([((self.emb[k].astype(np.float32)*self.scale[k,None])*w[:,None]).sum(0) for k,w in rows],np.float32)
        v=v@self.out.T;return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
    def rebuild(self):
        if not self.bank:return
        rows=encode([r['question'] for r in self.bank],self.idf);self.lex=lexical(rows);self.vec=self.embed(rows)
    def ask(self,q):
        if not self.bank or not isinstance(q,str) or not q.strip() or len(q.encode())>2048:return dict(status='abstain')
        rows=encode([q],self.idf);lex=(lexical(rows)@self.lex.T).toarray()[0];score=(1-self.mix)*lex+self.mix*(self.embed(rows)@self.vec.T)[0]
        j=int(score.argmax());confidence=float(score[j]);
        others=score.copy();others[j]=-np.inf;runner=float(others.max()) if len(others)>1 else 0.
        if confidence<self.threshold or confidence-runner<self.margin:return dict(status='abstain',similarity=confidence)
        key=lambda s:' '.join(s.casefold().split())
        matches=[r for r in self.bank if key(r['question'])==key(self.bank[j]['question'])]
        if len({key(r['answer']) for r in matches})>1:return dict(status='conflict',sources=[r['source'] for r in matches])
        return dict(status='recalled',similarity=confidence,**self.bank[j])
    def replace(self,rows):
        self.validate(rows);data=json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode('utf-8')
        if len(data)>8_000_000:raise ValueError('bank byte budget')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix='.axon-',dir=self.path.parent)
        try:
            with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        self.bank=rows;self.rebuild()
    def remember(self,record):
        self.validate([record]);self.replace([r for r in self.bank if r['source']!=record['source']]+[record])
    def forget(self,source):
        self.replace([r for r in self.bank if r['source']!=source])
