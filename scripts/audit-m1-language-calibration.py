"""Calibrate selective recall against missing same-domain answers.

Validation alone selects thresholds. The test split is diagnostic and has
already been used for the earlier retrieval metric. No answer labels at runtime.
"""
import importlib.util
import json
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('assoc',Path(__file__).with_name('audit-m1-associative-language.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
from axon_associative_runtime import Memory,encode,lexical
ROOT=a.OUT

def stats(score,missing=False):
    s=score.copy()
    if missing:np.fill_diagonal(s,-np.inf)
    order=np.argsort(-s,axis=1,kind='stable');first=order[:,0];values=s[np.arange(len(s)),first];second=s[np.arange(len(s)),order[:,1]]
    return values,values-second,first==np.arange(len(s))

def metrics(score,threshold,margin):
    v,m,correct=stats(score);wrong,wmargin,_=stats(score,True);accepted=(v>=threshold)&(m>=margin);absent=(wrong>=threshold)&(wmargin>=margin)
    return dict(n=len(v),accepted=int(accepted.sum()),correct=int((accepted&correct).sum()),wrong=int((accepted&~correct).sum()),false_when_missing=int(absent.sum()))

def main():
    memory=Memory(ROOT/'compact.npz',ROOT/'bank.json')
    def scores(split):
        rows=a.load(split);x,y=a.prepare(rows,memory.idf);return (1-memory.mix)*(lexical(y)@lexical(x).T).toarray()+memory.mix*(memory.embed(y)@memory.embed(x).T)
    val=scores('validation');test=scores('test');old=memory.threshold
    candidates=[]
    for t in np.linspace(old,1,81):
        for margin in np.linspace(0,.4,81):
            r=metrics(val,t,margin)
            if r['false_when_missing']<=int(.05*len(val)) and r['wrong']<=1:candidates.append((r['correct'],-r['false_when_missing'],-r['wrong'],-float(t),-float(margin)))
    if not candidates:raise RuntimeError('no admissible calibration')
    _,_,_,neg_t,neg_m=max(candidates);threshold=-neg_t;margin=-neg_m
    for name,s in [('validation',val),('test',test)]:
        print(json.dumps(dict(event='calibration',split=name,baseline=metrics(s,old,0),selective=metrics(s,threshold,margin))),flush=True)
    out=ROOT/'compact-selective.npz'
    with np.load(ROOT/'compact.npz',allow_pickle=False) as z:params={k:z[k] for k in z.files}
    params.update(threshold=np.array(threshold),margin=np.array(margin))
    with out.open('xb') as f:np.savez(f,**params)
    print(json.dumps(dict(event='selected',threshold=threshold,margin=margin,bytes=out.stat().st_size)),flush=True)

if __name__=='__main__':main()
