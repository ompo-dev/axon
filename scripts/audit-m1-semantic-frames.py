"""Induce open-slot semantic frames from ConceptNet cloze language.

Independent subject-group split. The subject and predicate labels are used
only during acquisition/evaluation, never passed to the parser at query
time. Cloze markers are supplied by the benchmark, so this is not free QA.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
from collections import Counter,defaultdict
spec=importlib.util.spec_from_file_location('directed',Path(__file__).with_name('audit-m1-directed-digestion.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
CLEAN='--clean' in sys.argv
ROOT=a.ROOT/('semantic-frames-clean' if CLEAN else 'semantic-frames')
def words(s):return re.findall(r'\[mask\]|[^\W_]+',s.casefold())
def split(subject):
    n=int.from_bytes(hashlib.sha256(('axon-frame-81239:'+subject.casefold()).encode()).digest()[:4],'little')%10
    return 'fit' if n<6 else 'val' if n<8 else 'test'
def frame(row):
    s=words(row['sub']);q=words(row['masked_sentence'])
    if not s or q.count('[mask]')!=1:return None
    matches=[i for i in range(len(q)-len(s)+1) if q[i:i+len(s)]==s]
    if len(matches)!=1:return None
    i=matches[0];return tuple(q[:i]+['@']+q[i+len(s):])
def acquire(rows,min_support):
    counts=defaultdict(Counter);subjects=defaultdict(set)
    for r in rows:
        f=frame(r)
        if f is not None:counts[f][r['pred']]+=1;subjects[f].add(r['sub'].casefold())
    # One relation per shape only if training evidence agrees.
    return [(f,next(iter(v)),len(subjects[f])) for f,v in sorted(counts.items()) if len(v)==1 and len(subjects[f])>=min_support and len(f)>2]
def parse(rules,s):
    q=words(s);hits=set();specificity=-1
    if q.count('[mask]')!=1:return None
    for p,rel,support in rules:
        i=p.index('@');after=len(p)-i-1
        if len(q)<=len(p)-1 or q[:i]!=list(p[:i]) or (after and q[-after:]!=list(p[i+1:])):continue
        v=q[i:len(q)-after]
        if not v or '[mask]' in v:continue
        score=len(p)-1
        if score>specificity:hits.clear();specificity=score
        if score==specificity:hits.add((rel,' '.join(v)))
    return next(iter(hits)) if len(hits)==1 else None
def evaluate(rules,rows):
    n=correct=emitted=rel_correct=0;records=[]
    for r in rows:
        got=parse(rules,r['masked_sentence']);expected=(r['pred'],' '.join(words(r['sub'])))
        n+=1;emitted+=got is not None;correct+=got==expected;rel_correct+=got is not None and got[0]==expected[0]
        records.append(dict(text=r['masked_sentence'],expected=expected,answer=got))
    return dict(n=n,emitted=emitted,correct=correct,relation_correct=rel_correct),records
def main():
    ROOT.mkdir(exist_ok=True);start=time.perf_counter()
    a.load()
    import pyarrow.parquet as pq
    rows=pq.read_table(a.ROOT/'conceptnet.parquet',columns=['sub','pred','masked_sentence']).to_pylist()
    groups={k:[] for k in ('fit','val','test')}
    excluded=0
    for r in rows:
        if CLEAN and not words(r['sub']):excluded+=1;continue
        groups[split(r['sub'])].append(r)
    assert not {r['sub'].casefold() for r in groups['fit']}&{r['sub'].casefold() for r in groups['test']}
    results=[]
    for support in (1,2,3,5,8):
        rules=acquire(groups['fit'],support);m,_=evaluate(rules,groups['val']);results.append((rules,support,m));a.emit(event='validation',support=support,rules=len(rules),**m)
    # Penalize false answers more than abstention; dev only.
    rules,support,_=max(results,key=lambda r:r[2]['correct']-2*(r[2]['emitted']-r[2]['correct']))
    b=json.dumps(rules,separators=(',',':')).encode()
    with (ROOT/'program.json').open('xb') as f:f.write(b)
    m,records=evaluate(rules,groups['test'])
    with (ROOT/'records.json').open('x',encoding='utf8') as f:json.dump(records,f,separators=(',',':'))
    a.emit(event='test',fit=len(groups['fit']),val=len(groups['val']),excluded_empty_subject=excluded,support=support,rules=len(rules),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),seconds=time.perf_counter()-start,**m)
if __name__=='__main__':main()
