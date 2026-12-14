"""Induce reusable object binding and temporal queries from QA evidence.

The operation vocabulary (bind, snapshot, count, set, previous distinct)
is an explicit hypothesis class, not learned from scratch. Inherit the
frozen location grammar; no teacher execution, gradients or test labels.
"""
from collections import Counter,defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
import time

spec=importlib.util.spec_from_file_location('events',Path(__file__).with_name('audit-m1-event-grammar.py'));g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
TRANSFER='--transfer' in sys.argv
ROOT=g.ROOT/('relations-v2' if TRANSFER else 'relations-v1')
SPECS={
 'object':('task_2-two_supporting_facts',[(54266,'22583ef2dbd7db2aa838e57466f4686d6c891fe4b385950cb972718f2607ee36'),(9390,'d5b965ca94ed5d5852a5d8cd8b3878ee34584af9f20f6b1454f233c282d71406'),(60232,'0b2db5702de5d7a237df32293ef94c45dacd5636b6bd22cf23ffbaf66df2bf6a')]),
 'chain':('task_3-three_supporting_facts',[(161171,'7be9aff728fef6cb02e2424747c409caaba87ebf77e5949b25da5b84f4ccdded'),(30595,'1d92628766bbabe2fa0fe72020d4cfd1629eb2e37ec06828cf81e4df6567aed5'),(177248,'764bb5af29c4d8d40bc8371b3602f77ab7f956abe31f3654770b6f5763690f10')]),
 'count':('task_7-counting',[(36791,'1f6f12e80d7d067dd51369d06d0645167367187449e198a9e329a8d2fb286f26'),(6905,'77723166923838788974278fa97620b1043bd9d2a4ca022f834ad1843f7a84d3'),(37407,'fd7506a3fdd6f535bf2bda698986dca40673bccf8ef44f1593b3fa5e0cae2623')]),
 'list':('task_8-lists_sets',[(35525,'8fdad9262e605412454ead5f3521ccaae54aa9b16b6a75a70260c38ce7b4e33d'),(6839,'f65a77f6250ddf4a817b5bb55847b1ccea7f88dc8ef6a28b1230f12dd1d45968'),(38905,'b5a33d416e237df892eebcef20a829b488b16a49f8c5614c4d43793c877cdf06')])
}
for name,(folder,specs) in SPECS.items():
    for split,(size,sha) in zip(('train','validation','test'),specs):g.FILES[name+'-'+split]=(folder,split,size,sha)

def parse(p,s):return g.match(p,g.words(s))
def question(rows):
    q=[g.words(r['question']) for r in rows];assert all(len(x)==len(q[0]) for x in q)
    varying=[i for i in range(len(q[0])) if len({x[i] for x in q})>1]
    assert 1<=len(varying)<=2
    return list(g.frame(q[0],dict(zip(varying,('@entity','@value')))))

def compile_events(row,parent,patterns):
    out=[]
    for line in row['passage'].splitlines():
        w=g.words(line)
        found=[m for p in parent['explicit'] if (m:=g.match(p,w)) is not None]
        if found:
            m=found[0];out.append((-1,m['@entity'],m['@value'],None));continue
        def match(p):
            if len(p)!=len(w):return None
            result={}
            for a,b in zip(p,w):
                if a in ('@entity','@value','@receiver'):result[a]=b
                elif a!=b:return None
            return result
        found=[(i,m) for i,p in enumerate(patterns) if (m:=match(p)) is not None]
        if len(found)==1:
            i,m=found[0];out.append((i,m['@entity'],m['@value'],m.get('@receiver')))
        else:out.append((-2,'','',None))
    return out

class World:
    def __init__(self):self.people={};self.objects={};self.last={};self.previous={}
    def locate(self,obj):
        v=self.objects.get(obj)
        return (self.people.get(v[1]) if v[0] else v[1]) if v else None
    def observe(self,event,ops):
        i,e,v,receiver=event
        if i==-2:return
        if i==-1:self.people[e]=v;changed=[o for o,p in self.objects.items() if p==(True,e)]
        else:
            op=ops[i]
            if op==0:return
            if op==3 and receiver is not None:self.objects[v]=(True,receiver)
            elif op==1:self.objects[v]=(True,e)
            elif e in self.people:self.objects[v]=(False,self.people[e])
            else:self.objects.pop(v,None)
            changed=[v]
        for o in changed:
            loc=self.locate(o);old=self.last.get(o)
            if loc is not None and loc!=old:
                if old is not None:self.previous[o,loc]=old
                self.last[o]=loc
    def held(self,e):return sorted(o for o,v in self.objects.items() if v==(True,e))

def check(w,kind,q,expected,count,empty):
    e=q['@entity']
    if kind=='object':return w.locate(e)==expected
    if kind=='chain':return w.previous.get((e,q['@value']))==expected
    a=w.held(e)
    if kind=='count':return count.get(len(a))==expected
    return (set(a)==set(expected.split(','))) if a else expected==empty

def main():
    ROOT.mkdir(exist_ok=False);start=time.perf_counter()
    parent=json.loads((g.ROOT/'grammar.json').read_text())
    fit={k:g.load(k+'-train') for k in SPECS};validation={k:g.load(k+'-validation') for k in SPECS}
    questions={k:question(v) for k,v in fit.items()}
    people=set(parent['entities']);places=set(parent['values']);objects={parse(questions['object'],r['question'])['@entity'] for r in fit['object']}
    patterns=Counter()
    for s in sorted({s for rows in fit.values() for r in rows for s in r['passage'].splitlines()}):
        w=g.words(s);e=[i for i,v in enumerate(w) if v in people];o=[i for i,v in enumerate(w) if v in objects]
        if len(e)==len(o)==1:patterns[g.frame(w,{e[0]:'@entity',o[0]:'@value'})]+=1
        if TRANSFER and len(e)==2 and len(o)==1:patterns[g.frame(w,{e[0]:'@entity',o[0]:'@value',e[1]:'@receiver'})]+=1
    patterns=sorted(p for p,n in patterns.items() if n>=2)
    assert 1<=len(patterns)<=32
    compiled={k:[(compile_events(r,parent,patterns),parse(questions[k],r['question']),r['answer']) for r in rows] for k,rows in fit.items()}
    # Independent evidence for each action: when it is the last event for
    # the queried object, compare the two hypotheses against the answer.
    votes=[[0,0] for _ in patterns]
    for events,q,answer in compiled['object']:
        p={};last=None
        for i,e,v,receiver in events:
            if i==-1:p[e]=v
            elif i>=0 and v==q['@entity']:last=(i,e,p.get(e))
        if last:
            i,e,at=last;votes[i][0]+=p.get(e)==answer;votes[i][1]+=at==answer
    ops=[1 if a>=b else 2 for a,b in votes]
    # Re-evaluate on independent list/count constraints by coordinate
    # search using exact, bounded programs. Learn empty set and count labels
    # by majority association with observed cardinalities.
    def labels(candidate):
        cs=defaultdict(Counter);es=Counter()
        for k in ('count','list'):
            for events,q,answer in compiled[k]:
                w=World()
                for e in events:w.observe(e,candidate)
                n=len(w.held(q['@entity']))
                if k=='count':cs[n][answer]+=1
                elif n==0:es[answer]+=1
        return {k:v.most_common(1)[0][0] for k,v in cs.items()},es.most_common(1)[0][0] if es else ''
    # Use fit only to estimate the labels and optimize program choices.
    def evaluate(candidate,subset,count,empty):
        correct=0
        for k,rows in subset.items():
            for events,q,answer in rows:
                w=World()
                for e in events:w.observe(e,candidate)
                correct+=check(w,k,q,answer,count,empty)
        return correct
    count,empty=labels(ops);initial=evaluate(ops,compiled,count,empty)
    # Optimize only if necessary; bound search to two sweeps, no test access.
    current=initial
    for sweep in range(2):
        if current==sum(map(len,compiled.values())):break
        changed=False
        for i in range(len(ops)):
            best=ops;bestc=current
            for op in ((0,1,2,3) if '@receiver' in patterns[i] else (0,1,2)):
                if op==ops[i]:continue
                candidate=ops.copy();candidate[i]=op;c,em=labels(candidate);v=evaluate(candidate,compiled,c,em)
                if v>bestc:best,bestc=candidate,v
            if best!=ops:ops,current=best,bestc;changed=True
        if not changed:break
    count,empty=labels(ops)
    validation_compiled={k:[(compile_events(r,parent,patterns),parse(questions[k],r['question']),r['answer']) for r in rows] for k,rows in validation.items()}
    model=dict(patterns=patterns,ops=ops,questions=questions,count=count,empty=empty)
    b=json.dumps(model,separators=(',',':')).encode();(ROOT/'program.json').write_bytes(b)
    g.emit(event='fit',patterns=len(patterns),votes=votes,ops=ops,initial=initial,correct=current,n=sum(map(len,compiled.values())),validation=evaluate(ops,validation_compiled,count,empty),validation_n=sum(map(len,validation_compiled.values())),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),seconds=time.perf_counter()-start)
    records=[]
    for k in SPECS:
        rows=g.load(k+'-test');seen={(r['passage'],r['question']) for r in fit[k]+validation[k]};rows=[r for r in rows if (r['passage'],r['question']) not in seen];correct=0;times=[]
        for r in rows:
            t=time.perf_counter();events=compile_events(r,parent,patterns);q=parse(questions[k],r['question']);w=World()
            for e in events:w.observe(e,ops)
            ok=check(w,k,q,r['answer'],count,empty);correct+=ok;times.append((time.perf_counter()-t)*1000)
            e=q['@entity'];a=w.locate(e) if k=='object' else w.previous.get((e,q['@value'])) if k=='chain' else count.get(len(w.held(e))) if k=='count' else ','.join(w.held(e)) or empty
            records.append(dict(kind=k,**r,predicted=a,correct=ok))
        g.emit(event='test',kind=k,n=len(rows),correct=correct,median_ms=statistics.median(times))
    (ROOT/'records.json').write_text(json.dumps(records,separators=(',',':')),encoding='utf-8')
if __name__=='__main__':main()
