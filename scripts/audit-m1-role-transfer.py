"""Factorized role transfer rather than exact fingerprint retrieval.

Use the same native ordered learner and HANS train labels, with disjoint
construction families for fitting, calibration and diagnostic evaluation.
No evaluation parse, template id or label reaches the learner. This HANS
evaluation set was consumed; do not call it a new independent benchmark.
"""
import hashlib,importlib.util,json,random,time
from pathlib import Path

def load(name,file):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=load('nli','audit-m1-entailment.py');r=load('role','audit-m1-role-abstraction.py');ROOT=a.ROOT

def rows(data,lex,mode):
    out=[]
    for x in data:
        p,h=r.fingerprint(x['sentence1'],x['sentence2'],lex,mode)
        def sentence(xs):return ' '.join(('rolevar'+v[1:].replace(':','').lower()) if v.startswith('@') else v for v in xs)
        out.append(dict(id=x['pairID'],premise=sentence(p),hypothesis=sentence(h),label=0 if x['gold_label']=='entailment' else 1,group=x['heuristic'],subcase=x['subcase']))
    return out

def main():
    out=ROOT/'role-transfer.json';assert not out.exists()
    train=r.read('hans-train.tsv','49245bd5fdb0b185dcbfbf48f0f16513c62ad5bc9fad0b8800dc48d6818ee5cf');evaluation=r.read('hans.tsv','c55b62feef9913070e88f38938dc2492018c945ac81f70139346472494124e79')
    hold=set(json.loads((ROOT/'role-abstraction.json').read_bytes())['heldout']);families=sorted({x['subcase'] for x in train}-hold,key=lambda s:hashlib.sha256(('axon-role-cal-2026:'+s).encode()).digest());cal=set(families[:4]);fit=set(families[4:]);assert len(fit)==20 and len(hold)==6 and len(cal)==4
    fit_rows=[x for x in train if x['subcase'] in fit];cal_rows=[x for x in train if x['subcase'] in cal];test_rows=[x for x in evaluation if x['subcase'] in hold];seen_rows=[x for x in evaluation if x['subcase'] in fit]
    lex=r.learn_lexicon(fit_rows,True);summaries=[];records=[]
    a.emit(event='protocol',fit=len(fit_rows),cal=len(cal_rows),test=len(test_rows),seen=len(seen_rows),fit_families=sorted(fit),cal_families=sorted(cal),holdout=sorted(hold))
    for mode in ('raw','noun','noun-verb'):
        training,calibration,test,seen=(rows(x,lex,mode) for x in (fit_rows,cal_rows,test_rows,seen_rows));path=ROOT/('transfer-'+mode+'.axen');assert not path.exists()
        p=a.Process('ordered',path);start=time.perf_counter();learned=0
        try:
            for epoch in range(8):
                xs=training.copy();random.Random(11489+epoch).shuffle(xs)
                for x in xs:
                    v=p.q('learn',premise=x['premise'],hypothesis=x['hypothesis'],label=x['label']);assert v.get('ok') is True;learned+=1
            assert p.q('save')=={'ok':True}
            before=a.infer(p,calibration[:16],True)
        finally:p.close()
        p=a.Process('ordered',path)
        try:
            c=a.infer(p,calibration,True);assert [(x['predicted'],x['confidence']) for x in before]==[(x['predicted'],x['confidence']) for x in c[:16]]
            threshold=a.select(c);t=a.infer(p,test,True);s=a.infer(p,seen,True)
        finally:p.close()
        report=dict(mode=mode,learned=learned,seconds=time.perf_counter()-start,threshold=threshold,cal=a.stats(c),cal_selective=a.stats(c,threshold),unseen=a.stats(t),unseen_selective=a.stats(t,threshold),seen=a.stats(s),seen_selective=a.stats(s,threshold),groups={g:a.stats([x for x in t if x['subcase']==g]) for g in sorted(hold)})
        summaries.append(report);a.emit(event='result',**report);records.extend(dict(mode=mode,**x) for x in t)
    with out.open('x',encoding='utf8') as f:json.dump(dict(summaries=summaries,records=records),f,separators=(',',':'))
    a.emit(event='frozen',sha256=hashlib.sha256(out.read_bytes()).hexdigest())

if __name__=='__main__':main()
