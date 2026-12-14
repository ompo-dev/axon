"""Acquire new query operators over already-learned ternary events.

The hypothesis class consists of equality-constrained tuple projections
and first/last matching event. No predefined question words or names.
The acquired event frames are frozen; only the query program is learned.
"""
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import statistics
import time

spec=importlib.util.spec_from_file_location('relations',Path(__file__).with_name('audit-m1-relational-events.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
g=a.g;ROOT=g.ROOT/'projections'
for split,size,sha in [
 ('train',64494,'4c2f833b7ccec64b0e9975cf5df93063052e29298ba7d089b714f52e05e15093'),
 ('validation',10308,'7a995989a9e1dfc986d6415b3999c985ff5e3d63323b2bf5f0eac73b2b389165'),
 ('test',74911,'fc35d21a5345be86d45d41aabc0cf6d9788ba794bbbb8819f52df69cc1ac3506')]:
    g.FILES['triple-'+split]=('task_5-three_argument_relations',split,size,sha)

def events(r,parent,model):
    return [(e,v,receiver) for i,e,v,receiver in a.compile_events(r,parent,model['patterns']) if i>=0 and model['ops'][i]==3]
def pattern(q,types):
    w=g.words(q);slots=[];pat=[]
    for s in w:
        if s in types:
            pat.append('@'+str(types[s]));slots.append(s)
        else:pat.append(s)
    return tuple(pat),slots
def candidates(pat):
    n=sum(x.startswith('@') for x in pat)
    for bound in itertools.permutations(range(3),n):
        for out in set(range(3))-set(bound):
            for rev in (False,True):yield (bound,out,rev)
def predict(program,values,events):
    bound,out,rev=program
    for e in reversed(events) if rev else events:
        if all(e[i]==v for i,v in zip(bound,values)):return e[out]
    return None
def main():
    ROOT.mkdir(exist_ok=False);start=time.perf_counter()
    parent=json.loads((g.ROOT/'grammar.json').read_text());model=json.loads((g.ROOT/'relations-v2/program.json').read_text())
    fit=g.load('triple-train');val=g.load('triple-validation')
    types={}
    for r in fit:
        for e,o,v in events(r,parent,model):types[e]=types[v]=0;types[o]=1
    grouped={}
    for r in fit:
        p,values=pattern(r['question'],types);grouped.setdefault(p,[]).append((values,events(r,parent,model),r['answer']))
    rules={}
    for p,rows in grouped.items():
        rules[p]=max(candidates(p),key=lambda c:sum(predict(c,v,e)==y for v,e,y in rows))
    def answer(r):
        # Match acquired patterns with open slots, not the known-name table.
        w=g.words(r['question']);ans=set()
        for p,c in rules.items():
            if len(p)==len(w) and all(x.startswith('@') or x==y for x,y in zip(p,w)):
                v=[y for x,y in zip(p,w) if x.startswith('@')];ans.add(predict(c,v,events(r,parent,model)))
        return next(iter(ans)) if len(ans)==1 else None
    payload=json.dumps([[p,c] for p,c in sorted(rules.items())],separators=(',',':')).encode();(ROOT/'program.json').write_bytes(payload)
    g.emit(event='fit',n=len(fit),correct=sum(answer(r)==r['answer'] for r in fit),validation_n=len(val),validation_correct=sum(answer(r)==r['answer'] for r in val),rules=len(rules),bytes=len(payload),seconds=time.perf_counter()-start,sha256=hashlib.sha256(payload).hexdigest())
    test=g.load('triple-test');seen={(r['passage'],r['question']) for r in fit+val};test=[r for r in test if (r['passage'],r['question']) not in seen];records=[];times=[]
    for r in test:
        t=time.perf_counter();y=answer(r);times.append((time.perf_counter()-t)*1000);records.append(dict(question=r['question'],expected=r['answer'],answer=y))
    (ROOT/'records.json').write_text(json.dumps(records,separators=(',',':')))
    g.emit(event='test',n=len(records),correct=sum(r['answer']==r['expected'] for r in records),median_ms=statistics.median(times))
if __name__=='__main__':main()
