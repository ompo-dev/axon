"""Expand discrete digestion to all 43k alphabetic vocabulary entries.

Random projected candidate search, then exact cosine reranking in blocks.
The stored AXDG graph contains only strings and integer neighbor IDs.
Benchmarks are loaded after the snapshot is written.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import time
import numpy as np
from scipy.stats import spearmanr

spec=importlib.util.spec_from_file_location('weights',Path(__file__).with_name('audit-m1-weight-assimilation.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ROOT=Path('.axon-memory/m1-weight-digestion-20261214')
OUT=Path('.axon-memory/m1-expanded-digestion-20261214')

def emit(**v):print(json.dumps(v),flush=True)
def main():
    OUT.mkdir(exist_ok=False);start=time.perf_counter()
    with a.SOURCE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.SHA
    meta,tensors,base=a.inspect(a.SOURCE);rows=a.word_rows(meta['tokenizer.ggml.tokens']);words=sorted(rows);e=a.normalize(a.q8_rows(a.SOURCE,base,tensors['token_embd.weight'],[rows[w] for w in words]))
    rng=np.random.default_rng(20261214);projection=rng.choice(np.array([-1.,1.],np.float32),size=(e.shape[1],256));p=a.normalize(e@projection)
    graph=np.empty((len(words),12),np.uint16)
    for start_row in range(0,len(words),128):
        ids=np.arange(start_row,min(start_row+128,len(words)));s=p[ids]@p.T;s[np.arange(len(ids)),ids]=-np.inf
        candidates=np.argpartition(-s,95,axis=1)[:,:96];del s
        # Rerank each shortlist with the original geometry, then discard.
        v=np.einsum('ijd,id->ij',e[candidates],e[ids]);rank=np.argsort(-v,axis=1)[:,:12]
        graph[ids]=np.take_along_axis(candidates,rank,axis=1)
        if start_row%8192==0:emit(event='progress',rows=start_row+len(ids),total=len(words))
    payload=OUT/'expanded.axdg'
    with payload.open('xb') as f:
        f.write(b'AXDG0001'+bytes.fromhex(a.SHA)+struct.pack('<H',len(words)))
        for w,row in zip(words,graph):
            b=w.encode();f.write(bytes([len(b)])+b+struct.pack('<12H',*row))
    emit(event='snapshot',words=len(words),edges=graph.size,bytes=payload.stat().st_size,sha256=hashlib.sha256(payload.read_bytes()).hexdigest(),seconds=time.perf_counter()-start)
    old=json.loads((ROOT/'digested.json').read_text(encoding='utf-8'));oldidx={w:i for i,w in enumerate(old['words'])};oldedges=[set(x) for x in old['neighbors']];idx={w:i for i,w in enumerate(words)};edges=[set(x) for x in graph.tolist()]
    def score(i,j,g):
        u,v=g[i],g[j];return len(u&v)/len(u|v)+int(j in u)+int(i in v)
    for name in ('simlex999.txt','wordsim353.tsv'):
        pairs=[(x.casefold(),y.casefold(),float(v)) for line in (ROOT/name).read_text(encoding='utf-8').splitlines() if line.strip() and not line.startswith('#') for x,y,v in [line.split('\t')]]
        full=[(x,y,v) for x,y,v in pairs if x in idx and y in idx];matched=[(x,y,v) for x,y,v in full if x in oldidx and y in oldidx]
        for subset,group in [('expanded',full),('same-intersection',matched)]:
            human=[v for _,_,v in group];pred=[score(idx[x],idx[y],edges) for x,y,_ in group]
            raw=[float(e[idx[x]]@e[idx[y]]) for x,y,_ in group];prior=[score(oldidx[x],oldidx[y],oldedges) for x,y,_ in group] if subset=='same-intersection' else None
            emit(event='test',benchmark=name,subset=subset,covered=len(group),total=len(pairs),graph=float(spearmanr(human,pred).statistic),embedding=float(spearmanr(human,raw).statistic),old=None if prior is None else float(spearmanr(human,prior).statistic))
    del e,p,projection
    emit(event='completed',seconds=time.perf_counter()-start)

if __name__=='__main__':main()
