"""Frozen PAWS semantic contrast reserve. Reuse AXON's native learner.

The task-specific labels are equivalence/non-equivalence, NOT entailment
and contradiction. Validation is for selection only; test is read after
all model hashes and thresholds have been written. No teacher is required.
"""
import hashlib,importlib.util,json,math,random,re,statistics,sys,time,urllib.request
from collections import Counter
from pathlib import Path
from scipy.stats import binomtest
ROOT=Path('.axon-memory/m1-paws-alignment-v1')
PROTOCOL=Path('evals/protocols/m1-paws-alignment-v1.json')
P=json.loads(PROTOCOL.read_bytes())
spec=importlib.util.spec_from_file_location('native',Path(__file__).with_name('audit-m1-entailment.py'));native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
# Existing local PyArrow installation is shared read-only; no package install.
try:import pyarrow.parquet as pq
except ImportError:
    sys.path.insert(0,str(Path.home()/'.devspace/worktrees/axon-8ea878ea/.axon-memory/m1-grounded-language-20261211/arrow-cpu'));import pyarrow.parquet as pq

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def emit(**kw):print(json.dumps(kw,separators=(',',':')),flush=True)
def write(path,obj):
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,separators=(',',':'),allow_nan=False)
def load(split):
    path=ROOT/(split+'.parquet');url=f"{P['source']}/resolve/{P['revision']}/{P['configuration']}/{split}-00000-of-00001.parquet"
    if not path.exists():
        with urllib.request.urlopen(url,timeout=60) as r:b=r.read(12_000_001)
        assert len(b)<=12_000_000 and hashlib.sha256(b).hexdigest()==P['sha256'][split]
        with path.open('xb') as f:f.write(b)
    assert digest(path)==P['sha256'][split]
    rows=pq.read_table(path).to_pylist();assert len(rows)=={'train':49401,'validation':8000,'test':8000}[split]
    return [dict(id=r['id'],a=r['sentence1'],b=r['sentence2'],label=1-int(r['label'])) for r in rows]
def tokens(s):return tuple(re.findall(r'[^\W_]+',s.casefold(),flags=re.UNICODE))
def key(r):return tuple(sorted((tokens(r['a']),tokens(r['b']))))
def fresh(rows,seen):
    out=[];keys=set(seen)
    for r in rows:
        k=key(r)
        if k not in keys:out.append(r);keys.add(k)
    return out
def predict(p,rows):
    out=[]
    for r in rows:
        t=time.perf_counter_ns();v=p.q('predict',premise=r['a'],hypothesis=r['b']).get('proposal');w=p.q('predict',premise=r['b'],hypothesis=r['a']).get('proposal');us=(time.perf_counter_ns()-t)/1000
        if v is None or w is None:label=conf=None;disagree=False
        else:
            probs=[(a+b)/2 for a,b in zip(v['probabilities'],w['probabilities'])];label=max(range(3),key=lambda i:probs[i]);conf=probs[label];disagree=v['label']!=w['label']
            if label==2:label=conf=None
        out.append(dict(id=r['id'],expected=r['label'],predicted=label,confidence=conf,correct=label==r['label'],disagree=disagree,us=us,bag=Counter(tokens(r['a']))==Counter(tokens(r['b']))))
    return out
def wilson(c,n):
    if not n:return None
    z=1.95996398454;p=c/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den;delta=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [mid-delta,mid+delta]
def summary(rows,threshold=0.):
    selected=[r for r in rows if r['confidence'] is not None and r['confidence']>=threshold];n=len(rows);c=sum(r['correct'] for r in selected);return dict(n=n,emitted=len(selected),correct=c,accuracy=c/n if n else None,accuracy_ci95=wilson(c,n),precision=c/len(selected) if selected else None,coverage=len(selected)/n if n else None,disagreements=sum(r['disagree'] for r in rows),by_label={str(i):dict(n=sum(r['expected']==i for r in rows),correct=sum(r['expected']==i and r['correct'] for r in selected)) for i in (0,1)},median_us=statistics.median(r['us'] for r in rows) if rows else None,p95_us=sorted(r['us'] for r in rows)[int(.95*n)] if n else None)
def threshold(rows):
    possible=[]
    for t in [0.]+[i/100 for i in range(50,101)]:
        r=summary(rows,t)
        if r['emitted']>=20 and r['precision']>=.95:possible.append((r['emitted'],-t))
    return -max(possible)[1] if possible else 2.
def consensus(predictions):
    rows=[]
    for group in zip(*(predictions[m] for m in ('lexical','ordered','aligned'))):
        a,b,c=group;assert a['id']==b['id']==c['id'];label=a['predicted'];agreed=label is not None and all(r['predicted']==label for r in group)
        rows.append(dict(id=a['id'],expected=a['expected'],predicted=label if agreed else None,confidence=min(r['confidence'] for r in group) if agreed else None,correct=agreed and label==a['expected'],disagree=not agreed,us=sum(r['us'] for r in group),bag=a['bag']))
    return rows
def main():
    ROOT.mkdir(parents=True,exist_ok=True);out=ROOT/'campaign.json';assert not out.exists();assert not (ROOT/'frozen.json').exists()
    train=load('train');val0=load('validation');train_keys={key(r) for r in train};val=fresh(val0,train_keys);seen=train_keys|{key(r) for r in val0};sentences={s for k in seen for s in k};major=Counter(r['label'] for r in train).most_common(1)[0][0]
    emit(event='protocol',sha256=digest(PROTOCOL),train=len(train),validation=len(val),excluded=len(val0)-len(val),majority=major)
    frozen={};calibration={};cal_predictions={};modes=('lexical','ordered','aligned')
    for mode in modes:
        path=ROOT/(mode+'.axen');assert not path.exists();p=native.Process(mode,path);learned=refused=0;start=time.perf_counter()
        try:
            for epoch in range(2):
                order=list(train);random.Random(P['seed']+epoch).shuffle(order)
                for r in order:
                    for a,b in [(r['a'],r['b']),(r['b'],r['a'])]:
                        v=p.q('learn',premise=a,hypothesis=b,label=r['label']);learned+=v.get('ok') is True;refused+=v.get('ok') is not True
                emit(event='epoch',mode=mode,epoch=epoch+1,learned=learned,refused=refused)
            assert p.q('save')=={'ok':True};before=predict(p,val[:16]);fit_seconds=time.perf_counter()-start
        finally:p.close()
        p=native.Process(mode,path)
        try:
            cal=predict(p,val);assert [(r['predicted'],r['confidence']) for r in before]==[(r['predicted'],r['confidence']) for r in cal[:16]]
        finally:p.close()
        t=threshold(cal);cal_predictions[mode]=cal;calibration[mode]=dict(all=summary(cal),selective=summary(cal,t));frozen[mode]=dict(sha256=digest(path),bytes=path.stat().st_size,threshold=t,learned=learned,refused=refused,fit_seconds=fit_seconds);emit(event='calibration',mode=mode,**frozen[mode],**calibration[mode])
    cal=consensus(cal_predictions);t=threshold(cal);frozen['consensus']=dict(threshold=t);calibration['consensus']=dict(all=summary(cal),selective=summary(cal,t));emit(event='calibration',mode='consensus',threshold=t,**calibration['consensus'])
    write(ROOT/'frozen.json',dict(protocol_sha256=digest(PROTOCOL),models=frozen,calibration=calibration));emit(event='frozen',sha256=digest(ROOT/'frozen.json'))
    # No model changes after this point.
    test0=load('test');test=fresh(test0,seen);fresh_ids={r['id'] for r in test if all(s not in sentences for s in key(r))};results={};predictions={}
    for mode in modes:
        path=ROOT/(mode+'.axen');assert digest(path)==frozen[mode]['sha256'];p=native.Process(mode,path)
        try:pred=predict(p,test)
        finally:p.close()
        predictions[mode]=pred;t=frozen[mode]['threshold'];results[mode]=dict(all=summary(pred),selective=summary(pred,t),bag=summary([r for r in pred if r['bag']]),fresh_sentences=summary([r for r in pred if r['id'] in fresh_ids]));emit(event='result',mode=mode,**results[mode])
    pred=consensus(predictions);predictions['consensus']=pred;t=frozen['consensus']['threshold'];results['consensus']=dict(all=summary(pred),selective=summary(pred,t),bag=summary([r for r in pred if r['bag']]),fresh_sentences=summary([r for r in pred if r['id'] in fresh_ids]));emit(event='result',mode='consensus',**results['consensus'])
    # Pairwise comparisons preserve the same denominator and count refusals as errors.
    paired={}
    for mode in ('lexical','ordered'):
        wins=sum(a['correct'] and not b['correct'] for a,b in zip(predictions['aligned'],predictions[mode]));losses=sum(b['correct'] and not a['correct'] for a,b in zip(predictions['aligned'],predictions[mode]));paired[mode]=dict(wins=wins,losses=losses,pvalue=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.)
    majority_correct=sum(r['label']==major for r in test);report=dict(n=len(test),original_test=len(test0),excluded=len(test0)-len(test),fresh_sentences=len(fresh_ids),majority=dict(label=major,correct=majority_correct),models=frozen,calibration=calibration,results=results,paired=paired,predictions=predictions)
    write(out,report);emit(event='completed',sha256=digest(out),n=len(test),fresh_sentences=len(fresh_ids),majority=majority_correct,paired=paired)
if __name__=='__main__':main()
