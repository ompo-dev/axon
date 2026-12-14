"""Evaluate grounded cross-frame reports with a subject-disjoint corpus.

The observed statements are synthetic renderings of labelled public facts,
not facts inferred from Qwen. The query is the original cloze wording.
No label is supplied to the native process except in its observed text.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import time

def module(name,path):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(path));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=module('integrated','audit-m1-integrated-session.py')
f=module('frames','audit-m1-semantic-frames.py')
root=f.a.ROOT/'semantic-frames-clean'
def main():
    path=root/'program.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='bf3a9f01acca68a1c2d311df6b728fd1d17f2d14ceb9e983de9d3fe3cce2e5ec'
    rules=json.loads(path.read_text(encoding='utf8'))
    f.a.load()
    import pyarrow.parquet as pq
    rows=pq.read_table(f.a.ROOT/'conceptnet.parquet',columns=['sub','obj_label','pred','masked_sentence']).to_pylist()
    cases=[]
    for r in rows:
        if f.split(r['sub'])!='test' or not f.words(r['sub']) or not f.words(r['obj_label']):continue
        options=[p for p,rel,_ in rules if rel==r['pred'] and tuple(p)!=f.frame(r)]
        if not options:continue
        cases.append((r,options))
    rng=random.Random(621711);rng.shuffle(cases);cases=cases[:256]
    assert len(cases)==256
    os.environ['AXON_FRAME_PATH']=str(path.resolve())
    p=a.Process(scope=4294967295)
    correct=reported=wrong=other_scope=edits=retractions=0;times=[];records=[]
    try:
        for i,(r,options) in enumerate(cases):
            assert p.q('reset')=={'ok':True}
            shape=rng.choice(options);subject=' '.join(f.words(r['sub']));obj=' '.join(f.words(r['obj_label']))
            def render(value,who=subject):
                return ' '.join(who if w=='@' else value if w=='[mask]' else w for w in shape)
            p.observe('distractor',render('azdistractor','zzunrelatedentity'))
            p.observe('target',render(obj))
            p.observe('foreign',render('azforeign'),2)
            t=time.perf_counter();result=p.ask(r['masked_sentence'],1);times.append((time.perf_counter()-t)*1000)
            if result['kind']=='reported':
                reported+=1
                values=result['reports']
                ok=values==[[obj,dict(id='target',session=1,speaker='narrator',text=render(obj),date='2026-01-01')]]
                correct+=ok;wrong+=not ok
                if ok:
                    foreign=p.ask(r['masked_sentence'],2)
                    other_scope+=foreign['kind']=='reported' and [x[0] for x in foreign['reports']]==['azforeign']
                    assert p.q('revise',id='target',text=render('azrevised'))['ok']
                    edited=p.ask(r['masked_sentence'],1)
                    edits+=edited['kind']=='reported' and [x[0] for x in edited['reports']]==['azrevised']
                    assert p.q('retract',id='target')['ok']
                    retractions+=p.ask(r['masked_sentence'],1)['kind']=='unknown'
            records.append(dict(query=r['masked_sentence'],observation=render(obj),expected=obj,response=result))
        print(json.dumps(dict(event='report',n=len(cases),reported=reported,correct=correct,wrong=wrong,scope_correct=other_scope,revision_correct=edits,retraction_correct=retractions,median_ms=statistics.median(times),**a.ram(p.p.pid))),flush=True)
        (root/'integrated-report-records.json').write_text(json.dumps(records,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    finally:p.close()
if __name__=='__main__':main()
