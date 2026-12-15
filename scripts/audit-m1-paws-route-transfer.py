"""Freeze sparse route selection on PAWS validation; transfer to MRPC."""
import hashlib,importlib.util,json,time,urllib.request
from collections import Counter
from pathlib import Path
s=importlib.util.spec_from_file_location('paws',Path(__file__).with_name('audit-m1-paws-alignment.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT;PROTOCOL=Path('evals/protocols/m1-paws-route-transfer-v1.json');P=json.loads(PROTOCOL.read_bytes());MODES=('lexical','ordered','aligned')
def stratum(r):
    x,y=a.tokens(r['a']),a.tokens(r['b']);u,v=set(x),set(y)
    if Counter(x)==Counter(y):return 'equal_bag'
    j=len(u&v)/max(1,len(u|v));return 'low' if j<.5 else 'medium' if j<.75 else 'high' if j<.9 else 'very_high'
def external(split):
    p=P['external'];path=ROOT/('mrpc-'+split+'.parquet');url=f"{p['source']}/resolve/{p['revision']}/mrpc/{split}-00000-of-00001.parquet"
    if not path.exists():
        with urllib.request.urlopen(url,timeout=45) as r:b=r.read(2_000_001)
        assert len(b)<2_000_000 and hashlib.sha256(b).hexdigest()==p['sha256'][split]
        with path.open('xb') as f:f.write(b)
    assert a.digest(path)==p['sha256'][split];rows=a.pq.read_table(path).to_pylist();assert len(rows)=={'train':3668,'validation':408}[split] and all(r['label'] in (0,1) for r in rows)
    return [dict(id=f"{split}:{r['idx']}",a=r['sentence1'],b=r['sentence2'],label=1-int(r['label'])) for r in rows]
def infer(mode,rows,manifest):
    path=ROOT/(mode+'.axen');assert a.digest(path)==manifest['models'][mode]['sha256'];p=a.native.Process(mode,path)
    try:return a.predict(p,rows)
    finally:p.close()
def main():
    out=ROOT/'route-transfer.json';assert not out.exists();frozen=ROOT/'frozen.json';assert a.digest(frozen)==P['frozen_parent_sha256'];manifest=json.loads(frozen.read_bytes());a.native.EXE=(ROOT/'entailment_probe.exe').resolve()
    train=a.load('train');v0=a.load('validation');val=a.fresh(v0,{a.key(r) for r in train});pred={m:infer(m,val,manifest) for m in MODES};groups=[stratum(r) for r in val]
    def choose(ids):
        scores={m:a.wilson(sum(pred[m][i]['correct'] for i in ids),len(ids))[0] for m in MODES};return max(MODES,key=lambda m:scores[m]),scores
    default,scores=choose(list(range(len(val))));routes={};cal={}
    for group in sorted(set(groups)):
        ids=[i for i,v in enumerate(groups) if v==group];route,stats=choose(ids);routes[group]=route if len(ids)>=64 else default;cal[group]=dict(n=len(ids),lower_bounds=stats,route=routes[group])
    a.write(ROOT/'router-frozen.json',dict(protocol_sha256=a.digest(PROTOCOL),parent_sha256=a.digest(frozen),default=default,routes=routes,calibration=cal));a.emit(event='frozen_router',default=default,routes=routes,sha256=a.digest(ROOT/'router-frozen.json'))
    # The new dataset is read only after route selection has been frozen.
    consumed=a.load('test');seen={s for r in train+v0+consumed for s in a.key(r)};rows=external('train')+external('validation');fresh=a.fresh([r for r in rows if all(s not in seen for s in a.key(r))],set());predictions={m:infer(m,fresh,manifest) for m in MODES};predictions['consensus']=a.consensus(predictions)
    routes_used=[routes.get(stratum(r),default) for r in fresh];routed=[None]*len(fresh)
    # Execute only the selected learner, rather than computing all three
    # predictions at inference; the other runs above are benchmark controls.
    for mode in MODES:
        ids=[i for i,m in enumerate(routes_used) if m==mode];got=infer(mode,[fresh[i] for i in ids],manifest)
        for i,r in zip(ids,got):
            control=predictions[mode][i];assert (r['predicted'],r['confidence'])==(control['predicted'],control['confidence']);routed[i]=r
    predictions['router']=routed;major=Counter(r['label'] for r in train).most_common(1)[0][0];results={m:a.summary(v) for m,v in predictions.items()};paired={m:dict(wins=sum(x['correct'] and not y['correct'] for x,y in zip(routed,predictions[m])),losses=sum(y['correct'] and not x['correct'] for x,y in zip(routed,predictions[m]))) for m in MODES}
    report=dict(n=len(fresh),original=len(rows),excluded=len(rows)-len(fresh),majority_correct=sum(r['label']==major for r in fresh),majority_oracle=max(Counter(r['label'] for r in fresh).values()),route_counts=dict(Counter(routes_used)),results=results,paired=paired,predictions=predictions);a.write(out,report);a.emit(event='result',sha256=a.digest(out),**{k:v for k,v in report.items() if k!='predictions'})
if __name__=='__main__':main()
