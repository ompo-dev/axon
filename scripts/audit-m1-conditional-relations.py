"""Acquire conditional discrete relations from examples, not from teacher.

Use the same subject-disjoint held-out rows as directed digestion. A
separate control uses the same evidence but no source-dependent signal.
Only previously frozen discrete tissue is used. No gold test input to
fitting, no restricted answer vocabulary, no memorized test-subject edges.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import time
import numpy as np

spec=importlib.util.spec_from_file_location('directed',Path(__file__).with_name('audit-m1-directed-digestion.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
t=a.t
ROOT=a.ROOT/'conditional'
def main():
    ROOT.mkdir(exist_ok=False);start=time.perf_counter()
    words,mem=t.restore();idx={w:i for i,w in enumerate(words)};groups={}
    for r in a.load():
        x,y,p=r['sub'].casefold(),r['obj'].casefold(),r['pred']
        if x in idx and y in idx and x!=y:groups.setdefault(p,{}).setdefault(idx[x],set()).add(idx[y])
    target=a.matrix(mem);df=np.asarray(target.sum(0)).ravel();idf=np.log1p((len(words)-df+.5)/(df+.5))
    total={};programs={};records=[]
    for pred,pairs in sorted(groups.items()):
        ids=sorted(pairs);random.Random(20261214).shuffle(ids)
        if len(ids)<60:continue
        fit=ids[:20];val=ids[20:40];test=ids[40:100]
        # Each demonstration is a pair of categorical fields, preserving
        # all known fit targets but giving each source equal mass.
        left=target[fit];ys=np.zeros((len(fit),t.K),np.float32)
        for i,x in enumerate(fit):
            for y in pairs[x]:ys[i,mem[y]]+=1/len(pairs[x])
        prior=ys.mean(0)
        def signals(ids):
            sim=(target[ids].multiply(idf)@left.T).toarray()
            base=(target[ids]@target.T).toarray()/t.D
            # Local evidence voting: each familiar source transfers its
            # target-field distribution. This composes a new subject from
            # old categorical memberships rather than memorizing an edge.
            outputs={}
            for exp in (1,2,4):
                w=sim**exp
                cond=(w@ys)/(np.maximum(w.sum(1,keepdims=True),1e-8))
                for alpha in (0.,.25,.5):
                    f=cond*(1-alpha)+alpha*prior
                    for penalty in (0.,.5):
                        # Suppress a frequent landmark when it is ubiquitous
                        # over the vocabulary, not when it is merely rare.
                        score=(target@(f*(idf**penalty)).T).T
                        score=score/np.maximum(score.max(1,keepdims=True),1e-8)
                        for blend in (0.,.25):
                            key=(exp,alpha,penalty,blend)
                            outputs[key]=a.ranking(score+blend*base,ids)
            score=np.asarray(target@prior).reshape(1,-1)
            outputs['prior']=a.ranking(np.repeat(score,len(ids),axis=0),ids)
            outputs['neighbor']=a.ranking(base,ids)
            return outputs
        def count(ids,ranks):
            return (sum(r[0] in pairs[x] for x,r in zip(ids,ranks)),sum(any(y in pairs[x] for y in r) for x,r in zip(ids,ranks)))
        valid=signals(val);chosen=max((k for k in valid if isinstance(k,tuple)),key=lambda k:count(val,valid[k]))
        best=max(valid,key=lambda k:count(val,valid[k]));res=signals(test)
        actual={'conditional':res[chosen],'selected':res[best],'prior':res['prior'],'neighbor':res['neighbor']}
        row={}
        for k,v in actual.items():
            c,c5=count(test,v);row[k]=[c,c5];z=total.setdefault(k,[0,0,0]);z[0]+=c;z[1]+=c5;z[2]+=len(test)
        programs[pred]=dict(examples=[[words[x],[words[y] for y in sorted(pairs[x])]] for x in fit],conditional=chosen,selected=best)
        for i,x in enumerate(test):records.append(dict(predicate=pred,subject=words[x],gold=[words[y] for y in sorted(pairs[x])],**{k:[words[y] for y in v[i]] for k,v in actual.items()}))
        a.emit(event='relation',name=pred,n=len(test),chosen=chosen,selected=best,results=row)
    for n,r in [('programs.json',programs),('records.json',records)]:
        (ROOT/n).write_text(json.dumps(r,separators=(',',':')),encoding='utf8')
    a.emit(event='summary',n=len(records),totals=total,bytes=(ROOT/'programs.json').stat().st_size,sha256=hashlib.sha256((ROOT/'programs.json').read_bytes()).hexdigest(),seconds=time.perf_counter()-start)
if __name__=='__main__':main()
