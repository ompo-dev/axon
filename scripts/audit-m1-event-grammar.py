"""Acquire episodic update frames from public bAbI QA supervision.

The hypothesis class is explicit: literal sentence fragments, two variable
slots, last mention focus, and first/last write. No predefined names, places,
verbs or pronouns. This experiment is additional learning, NOT extraction
of dialogue competence from Qwen's weights.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time
from urllib.request import urlopen

ROOT=Path('.axon-memory/m1-babi-state-20261214')
REV='37f7914597816ab37438f56580c2639d299111cf'
DATA=Path('.axon-memory/m1-grounded-language-20261211')
sys.path.insert(0,str((DATA/'arrow-cpu').resolve()))
import pyarrow.parquet as pq
FILES={
    'coref-train':('task_11-basic_coreference','train',29385,'fbc36df337f4b804152289dbceab498f294d7a8a719b2fd6c6cd3339679a1f94'),
    'coref-validation':('task_11-basic_coreference','validation',6391,'0546f42b2736bb306d5c4350212807602c5fe65dae7b40c0b669c664fdfaa13e'),
    'coref-test':('task_11-basic_coreference','test',32681,'93353c6a8776c23f486d8e0d4f45700b0643c1490f6b7d98dcd83d055ec637b7'),
    'single-test':('task_1-single_supporting_fact','test',30298,'4de5620ca1d72f4271404ca1ddb905fc70b92ea50820599170f0325eab3df7b0'),
}
def emit(**r):print(json.dumps(r),flush=True)
def load(name):
    folder,split,size,sha=FILES[name];p=ROOT/(name+'.parquet')
    if not p.exists():
        with urlopen(f'https://huggingface.co/datasets/RawthiL/babi_tasks/resolve/{REV}/data/{folder}/babi-{split}.parquet',timeout=60) as r:b=r.read(size+1)
        assert len(b)==size and hashlib.sha256(b).hexdigest()==sha
        with p.open('xb') as f:f.write(b)
    assert p.stat().st_size==size and hashlib.sha256(p.read_bytes()).hexdigest()==sha
    rows=pq.read_table(p).to_pylist();emit(event='source',name=name,rows=len(rows),sha256=sha)
    return rows

def words(s):return s.strip().rstrip('.?').split()

def frame(s,slots):return tuple(slots.get(i,w) for i,w in enumerate(s))
def match(pattern,s):
    if len(pattern)!=len(s):return None
    result={}
    for a,b in zip(pattern,s):
        if a in ('@entity','@value'):result[a]=b
        elif a!=b:return None
    return result
def induce(rows):
    questions=[words(r['question']) for r in rows];n=len(questions[0])
    assert all(len(x)==n for x in questions)
    var=[i for i in range(n) if len({x[i] for x in questions})>1]
    if len(var)!=1:raise ValueError('unsupported question class')
    q=frame(questions[0],{var[0]:'@entity'});entities={x[var[0]] for x in questions};values={r['answer'] for r in rows}
    assert not entities&values
    explicit=Counter();implicit=Counter()
    for s in sorted({s for r in rows for s in r['passage'].splitlines()}):
        w=words(s);ent=[i for i,v in enumerate(w) if v in entities];val=[i for i,v in enumerate(w) if v in values]
        if len(val)!=1 or len(ent)>1:continue
        if ent:explicit[frame(w,{ent[0]:'@entity',val[0]:'@value'})]+=1
        else:implicit[frame(w,{val[0]:'@value'})]+=1
    return dict(question=q,explicit=sorted(p for p,c in explicit.items() if c>=2),implicit=sorted(p for p,c in implicit.items() if c>=2),entities=sorted(entities),values=sorted(values))

class Session:
    def __init__(self,model,policy):
        self.model=model;self.policy=policy;self.state={};self.focus=None
    def observe(self,s):
        w=words(s);result=set()
        for p in self.model['explicit']:
            if (m:=match(p,w)) is not None:result.add((m['@entity'],m['@value'],True))
        for p in self.model['implicit']:
            if (m:=match(p,w)) is not None and self.focus is not None and self.policy!='explicit-only':result.add((self.focus,m['@value'],False))
        if len(result)!=1:self.focus=None;return False
        key,val,explicit=next(iter(result))
        if explicit:self.focus=key
        if self.policy!='first-write' or key not in self.state:self.state[key]=val
        return True
    def ask(self,s):
        m=match(self.model['question'],words(s))
        return self.state.get(m['@entity']) if m else None

def run(model,policy,row):
    s=Session(model,policy)
    for line in row['passage'].splitlines():s.observe(line)
    return s.ask(row['question'])
def score(rows,m,p):return sum(run(m,p,r)==r['answer'] for r in rows)
def rename(row,m,seed):
    # Rename BOTH entity and value categories to novel symbols. Grammar and
    # relation policy do not see the mapping; no target-specific adaptation.
    rng=random.Random(seed);mapping={v:f'z{rng.randrange(10**8):08d}q' for v in m['entities']+m['values']}
    def replace(s):
        import re
        return re.sub(r'\b\w+\b',lambda a:mapping.get(a[0],a[0]),s)
    return {**row,'passage':replace(row['passage']),'question':replace(row['question']),'answer':mapping.get(row['answer'],row['answer'])}
def main():
    ROOT.mkdir(exist_ok=True);start=time.perf_counter();train=load('coref-train');m=induce(train);val=load('coref-validation')
    policies=['explicit-only','first-write','last-write'];selection={p:score(val,m,p) for p in policies};m['policy']=max(policies,key=selection.get)
    payload=json.dumps(m,ensure_ascii=False,separators=(',',':')).encode();out=ROOT/'grammar.json'
    with out.open('xb') as f:f.write(payload)
    emit(event='fit',train=len(train),validation=len(val),selection=selection,chosen=m['policy'],explicit=len(m['explicit']),implicit=len(m['implicit']),bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),seconds=time.perf_counter()-start)
    seen={(r['passage'],r['question']) for r in train+val}
    records=[]
    for name in ('coref-test','single-test'):
        rows=load(name);held=[r for r in rows if (r['passage'],r['question']) not in seen];times=[];correct=renamed=0;controls={p:score(held,m,p) for p in policies}
        for i,r in enumerate(held):
            t=time.perf_counter();v=run(m,m['policy'],r);times.append((time.perf_counter()-t)*1000);correct+=v==r['answer']
            z=rename(r,m,20261214+i);a=run(m,m['policy'],z);renamed+=a==z['answer'];records.append(dict(split=name,original=r,answer=v,renamed=z,renamed_answer=a))
        emit(event='test',split=name,total=len(rows),overlap=len(rows)-len(held),test=len(held),correct=correct,renamed_correct=renamed,controls=controls,median_ms=statistics.median(times))
    with (ROOT/'records.json').open('x',encoding='utf-8') as f:json.dump(records,f,ensure_ascii=False,separators=(',',':'))
if __name__=='__main__':main()
