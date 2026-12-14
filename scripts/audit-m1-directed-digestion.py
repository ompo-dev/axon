"""Static OV-circuit digestion, with disjoint-subject ConceptNet evaluation.

No Qwen generation, forward pass, gradients or teacher outputs. Each frozen
head contributes categorical landmark incidence. This is a static linear
projection of embedding rows, not a causal interpretation of contextual
attention. Gold data is read only after the artifact is frozen.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import struct
import sys
import time
import numpy as np
from scipy.sparse import csr_matrix

spec=importlib.util.spec_from_file_location('tissue',Path(__file__).with_name('audit-m1-relational-tissue.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
a=t.a
ROOT=Path('.axon-memory/m1-directed-digestion-20261214')
HEADS=((7,0),(14,4),(21,8),(27,12))
SHA='098c8681553fb1795b74cb32b3fd9438936a7631f9d93cc3b33ad2f8f48f21ee'
def emit(**d):print(json.dumps(d),flush=True)
def digest():
    start=time.perf_counter()
    with a.SOURCE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.SHA
    tissue=t.ROOT/'tissue.axti';b=tissue.read_bytes()
    assert hashlib.sha256(b).hexdigest()=='994a6bc21f650360c1c8074503c88b1af7b09a6424d83655dd1e0f6b03920555'
    words,mem=t.restore();anchors=np.frombuffer(b,dtype='<u2',count=t.K,offset=46)
    meta,ts,base=a.inspect(a.SOURCE);rows=a.word_rows(meta['tokenizer.ggml.tokens'])
    e=a.normalize(a.q8_rows(a.SOURCE,base,ts['token_embd.weight'],[rows[w] for w in words]))
    result=[]
    for layer,head in HEADS:
        start_head=time.perf_counter();prefix=f'blk.{layer}.attn_'
        v=a.q8_rows(a.SOURCE,base,ts[prefix+'v.weight'],list(range((head//2)*128,(head//2+1)*128)))
        o=a.q8_rows(a.SOURCE,base,ts[prefix+'output.weight'],list(range(1024)))[:,head*128:(head+1)*128]
        # E V^T O^T E_anchor^T; factored to avoid a dense vocabulary square.
        source=e@v.T;target=o.T@e[anchors].T
        membership=np.empty((len(words),t.D),dtype='<u2')
        for i in range(0,len(words),256):
            s=source[i:i+256]@target
            membership[i:i+len(s)]=np.sort(np.argpartition(-s,t.D-1,axis=1)[:,:t.D],axis=1)
        result.append(membership)
        emit(event='head',layer=layer,head=head,seconds=time.perf_counter()-start_head)
    payload=b'AXOV0001'+bytes.fromhex(a.SHA)+bytes.fromhex(hashlib.sha256(b).hexdigest())+struct.pack('<HHHH',len(words),t.K,t.D,len(HEADS))+bytes(x for h in HEADS for x in h)+b''.join(r.tobytes() for r in result)
    p=ROOT/'directed.axov'
    with p.open('xb') as f:f.write(payload)
    emit(event='frozen',bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),seconds=time.perf_counter()-start,words=len(words),heads=len(HEADS))
    return words,mem,result
def load():
    p=ROOT/'conceptnet.parquet'
    if not p.exists():
        from urllib.request import urlopen
        with urlopen('https://huggingface.co/datasets/facebook/lama/resolve/refs%2Fconvert%2Fparquet/conceptnet/train/0000.parquet',timeout=60) as f:b=f.read(2283380)
        assert len(b)==2283379 and hashlib.sha256(b).hexdigest()==SHA
        with p.open('xb') as f:f.write(b)
    assert p.stat().st_size==2283379 and hashlib.sha256(p.read_bytes()).hexdigest()==SHA
    sys.path.insert(0,str((a.DATA/'arrow-cpu').resolve()))
    import pyarrow.parquet as pq
    return pq.read_table(p,columns=['sub','obj','pred']).to_pylist()
def matrix(mem):
    return csr_matrix((np.ones(mem.size,np.float32),mem.ravel(),np.arange(0,mem.size+1,mem.shape[1])),shape=(len(mem),t.K))
def ranking(scores,ids):
    scores[np.arange(len(ids)),ids]=-1e9
    # Stable full-vocabulary ranking, deterministic lexical tie break.
    return np.argsort(-scores,axis=1,kind='stable')[:,:5]
def main():
    ROOT.mkdir(exist_ok=True)
    if '--frozen' in sys.argv:
        b=(ROOT/'directed.axov').read_bytes()
        assert hashlib.sha256(b).hexdigest()=='52ddd308b1e3a242053ac9f25a25637864ab4ddba2a2fbffdd64dbdccf672504'
        words,mem=t.restore();heads=np.frombuffer(b,dtype='<u2',offset=88).reshape(len(HEADS),len(words),t.D)
    else:words,mem,heads=digest()
    start=time.perf_counter()
    idx={w:i for i,w in enumerate(words)};rows=load();groups={};all_rows={}
    for r in rows:
        x,y,p=r['sub'].casefold(),r['obj'].casefold(),r['pred']
        all_rows.setdefault(p,set()).add(x)
        if x in idx and y in idx and x!=y:groups.setdefault(p,{}).setdefault(idx[x],set()).add(idx[y])
    target=matrix(mem);rng=np.random.default_rng(926531)
    # Fixed global shuffled source assignments, preserves degree and output
    # landmark distributions, destroys the source-specific OV association.
    mats=[matrix(h) for h in heads];null=[m[rng.permutation(len(words))] for m in mats]
    total={};records=[];programs={}
    for pred,pairs in sorted(groups.items()):
        ids=sorted(pairs);random.Random(20261214).shuffle(ids)
        if len(ids)<60:
            emit(event='skip',relation=pred,sources=len(all_rows[pred]),covered=len(ids));continue
        fit=ids[:20];val=ids[20:40];test=ids[40:100]
        examples=[(x,min(pairs[x])) for x in fit];delta,typ,n=t.relation(mem,examples)
        def scores(ids,matrices):
            base=(target[ids]@target.T).toarray()
            rule=base*n+np.asarray(target@(delta+typ),dtype=np.float32).reshape(1,-1)
            h=[(m[ids]@target.T).toarray() for m in matrices]
            return [base,rule/n,*h,*[rule/n+v for v in h]]
        def evaluate(ids,matrices):
            return [ranking(s,ids) for s in scores(ids,matrices)]
        def count(ids,ranks):
            return sum(r[0] in pairs[x] for x,r in zip(ids,ranks))
        names=['neighbor','relation',*[f'ov{i}' for i in range(4)],*[f'fusion{i}' for i in range(4)]]
        valid=evaluate(val,mats);shuffled_valid=evaluate(val,null)
        choose=max(range(len(names)),key=lambda i:count(val,valid[i]))
        directed=max(range(2,len(names)),key=lambda i:count(val,valid[i]))
        shuffled=max(range(2,len(names)),key=lambda i:count(val,shuffled_valid[i]))
        actual=evaluate(test,mats);shuffled_test=evaluate(test,null)
        results={'neighbor':actual[0],'relation':actual[1],'selected':actual[choose],'directed':actual[directed],'null':shuffled_test[shuffled]}
        d={}
        for k,v in results.items():
            c=count(test,v);c5=sum(any(j in pairs[x] for j in r) for x,r in zip(test,v));d[k]=[c,c5]
            s=total.setdefault(k,[0,0,0]);s[0]+=c;s[1]+=c5;s[2]+=len(test)
        programs[pred]=dict(examples=[[words[x],words[y]] for x,y in examples],selected=names[choose],directed=names[directed],null=names[shuffled])
        for i,x in enumerate(test):
            records.append(dict(predicate=pred,subject=words[x],gold=[words[y] for y in sorted(pairs[x])],**{k:[words[j] for j in v[i]] for k,v in results.items()}))
        emit(event='relation',name=pred,sources=len(all_rows[pred]),covered=len(ids),fit=len(fit),val=len(val),test=len(test),selected=names[choose],directed=names[directed],null=names[shuffled],results=d)
    for filename,data in [('programs.json',programs),('records.json',records)]:
        with (ROOT/filename).open('x',encoding='utf8') as f:json.dump(data,f,separators=(',',':'))
    emit(event='summary',relations=len(programs),source_rows=len(rows),test=len(records),totals=total,seconds=time.perf_counter()-start)
if __name__=='__main__':main()
