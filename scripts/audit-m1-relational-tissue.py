"""Digest weights into categorical landmark incidence, then learn relations.

No query-specific edges, teacher execution, retained floats or original
neural parameters. Word names and semantic landmark memberships survive.
The entire tissue is frozen before the new BATS corpus is read. A relation
is an integer vote program learned from labelled demonstrations, not a
stored answer for each source. Full-vocabulary ranking, no answer shortlist.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import struct
import sys
import time
from urllib.request import urlopen
import numpy as np

spec=importlib.util.spec_from_file_location('weight',Path(__file__).with_name('audit-m1-weight-assimilation.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ROOT=Path('.axon-memory/m1-relational-tissue-20261214')
OUT=ROOT if '--retest' not in sys.argv else ROOT/'retest'
REV='276f0c6f22cbc5acfd0d93730568d7e545dff68d'
K=2048;D=32
def emit(**v):print(json.dumps(v),flush=True)
def digest():
    start=time.perf_counter()
    with a.SOURCE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.SHA
    meta,tensors,base=a.inspect(a.SOURCE);rows=a.word_rows(meta['tokenizer.ggml.tokens']);words=sorted(rows)
    e=a.normalize(a.q8_rows(a.SOURCE,base,tensors['token_embd.weight'],[rows[w] for w in words]))
    # Landmarks are actual vocabulary concepts, selected without task labels.
    rng=np.random.default_rng(271828);anchors=np.sort(rng.choice(len(words),K,replace=False))
    membership=np.empty((len(words),D),np.uint16)
    for i in range(0,len(words),256):
        s=e[i:i+256]@e[anchors].T;membership[i:i+len(s)]=np.sort(np.argpartition(-s,D-1,axis=1)[:,:D],axis=1)
    p=ROOT/'tissue.axti'
    if p.exists():
        assert hashlib.sha256(p.read_bytes()).hexdigest()=='994a6bc21f650360c1c8074503c88b1af7b09a6424d83655dd1e0f6b03920555'
        return e
    with p.open('xb') as f:
        f.write(b'AXTI0001'+bytes.fromhex(a.SHA)+struct.pack('<HHH',len(words),K,D)+struct.pack('<'+str(K)+'H',*anchors))
        for w,row in zip(words,membership):
            b=w.encode();f.write(bytes([len(b)])+b+struct.pack('<'+str(D)+'H',*row))
    emit(event='digest',words=len(words),landmarks=K,memberships=int(membership.size),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),seconds=time.perf_counter()-start)
    return e

def restore():
    b=(ROOT/'tissue.axti').read_bytes();assert b[:8]==b'AXTI0001';n,k,d=struct.unpack_from('<HHH',b,40);assert k==K and d==D;pos=46+2*k;words=[];rows=[]
    for _ in range(n):
        length=b[pos];pos+=1;words.append(b[pos:pos+length].decode());pos+=length;rows.append(struct.unpack_from('<'+str(d)+'H',b,pos));pos+=2*d
    assert pos==len(b);return words,np.array(rows,dtype=np.int32)

def corpus():
    p=ROOT/'bats.json'
    if p.exists():b=p.read_bytes()
    else:
        with urlopen('https://huggingface.co/datasets/marzena/bats/resolve/'+REV+'/bats_3.0.json',timeout=60) as f:b=f.read(532525)
    assert len(b)==532524
    # Verify exact git blob from the pinned repository metadata.
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()=='58393e31d9941e3321793c53b06b7aece5c74c40'
    p.write_bytes(b);emit(event='source',bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
    groups={}
    for r in json.loads(b):
        groups.setdefault(r['sub_category'],{}).setdefault(r['target'].casefold(),set()).update(v.casefold() for v in r['candidates'])
    return groups

def relation(members,fit):
    # All integer counts. Mean source-to-target change and target-class
    # evidence are separate; the current subject is added at query time.
    u=np.bincount(members[[i for i,j in fit]].ravel(),minlength=K)
    v=np.bincount(members[[j for i,j in fit]].ravel(),minlength=K)
    return v-u,v,len(fit)
def rank(members,x,rule,method):
    delta,target,n=rule
    weight=method[0]*delta+method[1]*target
    weight=weight.copy();weight[members[x]]+=method[2]*n
    # Do not use the minimum signed integer: negating it wraps around.
    s=weight[members].sum(1);s[x]=-1_000_000_000
    return np.argsort(-s,kind='stable')[:5].tolist()

def main():
    OUT.mkdir(exist_ok=False);e=digest();words,mem=restore();idx={w:i for i,w in enumerate(words)};groups=corpus()
    # Dense geometry is held only as an offline control, never used by
    # discrete relation programs. No fitting or inference on teacher network.
    configs=[(0,0,1),(1,0,1),(2,0,1),(1,1,1),(1,2,1),(2,1,1),(0,1,1),(1,1,2)]
    records=[];programs={};summary=[];rng=random.Random(314159)
    for key,pairs in sorted(groups.items()):
        matched={idx[x]:{idx[y] for y in ys if y in idx} for x,ys in pairs.items() if x in idx}
        matched={x:y for x,y in matched.items() if y};ids=sorted(matched);random.Random(314159).shuffle(ids)
        if len(ids)<12:emit(event='skip',relation=key,total=len(pairs),covered=len(ids));continue
        fit=ids[:min(10,len(ids)//3)];valid=ids[len(fit):len(fit)+max(3,len(ids)//5)];test=ids[len(fit)+len(valid):]
        # One lexicographically first valid calibration answer per source.
        examples=[(x,min(matched[x])) for x in fit];rule=relation(mem,examples)
        def score(c,subset):return sum(rank(mem,x,rule,c)[0] in matched[x] for x in subset)
        config=max(configs,key=lambda c:score(c,valid));programs[key]=dict(examples=[[words[x],words[y]] for x,y in examples],config=config)
        u=e[[x for x,y in examples]];v=e[[y for x,y in examples]];diff=(v-u).mean(0)
        n_ok=n5=dense=neighbor=0
        for x in test:
            t=time.perf_counter();p=rank(mem,x,rule,config);ms=(time.perf_counter()-t)*1000
            s=e@a.normalize((e[x]+diff)[None,:])[0];s[x]=-np.inf;d=int(s.argmax())
            q=rank(mem,x,rule,(0,0,1))[0];n_ok+=p[0] in matched[x];n5+=any(j in matched[x] for j in p);dense+=d in matched[x];neighbor+=q in matched[x]
            records.append(dict(relation=key,word=words[x],expected=[words[j] for j in sorted(matched[x])],predicted=[words[j] for j in p],dense=words[d],neighbor=words[q],ms=ms))
        result=dict(event='relation',relation=key,total=len(pairs),covered=len(ids),fit=len(fit),validation=len(valid),test=len(test),config=config,correct=n_ok,top5=n5,dense=dense,neighbor=neighbor);summary.append(result);emit(**result)
    (OUT/'programs.json').write_text(json.dumps(programs,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    (OUT/'records.json').write_text(json.dumps(records,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    emit(event='summary',families=len(summary),**{k:sum(r[k] for r in summary) for k in ('total','covered','fit','validation','test','correct','top5','dense','neighbor')},median_ms=float(np.median([r['ms'] for r in records])),program_bytes=(OUT/'programs.json').stat().st_size)
if __name__=='__main__':main()
