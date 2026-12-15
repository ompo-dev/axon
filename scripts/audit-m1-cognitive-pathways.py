"""Matched access traces over real dialogue retrieval, with a cold control.

No answer labels enter the process. All policies must return identical
responses. Repeated questions are an artificial workload, not new language
generalization. The logical clock counts requests; no biological time claim.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

spec=importlib.util.spec_from_file_location('i',Path(__file__).with_name('audit-m1-integrated-session.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ROOT=a.a.ROOT;FRESH='--fresh' in sys.argv;WINDOW='--window' in sys.argv or FRESH;OUT=ROOT/('pathways-fresh' if FRESH else 'pathways-window' if WINDOW else 'pathways')

def main():
    OUT.mkdir(exist_ok=False);rng=random.Random(99391 if FRESH else 43127)
    convs=[c for c in a.a.load('conv.json') if c['sample_id'] not in a.a.DEV]
    c=sorted(convs,key=lambda c:-len(c['qa']))[int(FRESH)];sid=c['sample_id']
    queries=list(dict.fromkeys((r.get(sp) or '',r[field]) for r in c['qa'] for field,sp in a.a.STYLES.values() if isinstance(r.get(field),str) and r[field].strip() and len((r.get(sp) or '').encode())+len(r[field].encode())<=512))
    assert len(queries)>=440,len(queries)
    rng.shuffle(queries)
    hot,new,scan=(queries[:64],queries[64:160],queries[160:440]) if FRESH else (queries[:32],queries[32:96],queries[96:440])
    # Same trace across all policies. Unseen one-pass requests serve as
    # interference, not as labelled QA. Revisit old paths after a shift.
    phases=[
        ('cold',queries[:128]),
        ('practice',[rng.choice(hot) for _ in range(1024)]),
        ('interference',scan),
        ('return',hot*4),
        ('shift',[rng.choice(new) for _ in range(1024)]),
        ('old_revisit',hot*2),
        ('mixed',[rng.choice(hot if rng.random()<.25 else new) for _ in range(512)]),
    ]
    trace=[(phase,s,q) for phase,rs in phases for s,q in rs]
    (OUT/'protocol.json').write_text(json.dumps(trace,ensure_ascii=False,separators=(',',':')),encoding='utf8')
    snapshot=ROOT/'native'/(sid+'.json');reference=[];summary=[]
    for mode in (('off','lru','adaptive','window') if WINDOW else ('off','lru','adaptive')):
        os.environ['AXON_PATH_MODE']=mode
        p=a.Process(snapshot,scope=4294967295)
        times=[];cursor=0
        try:
            prev=p.q('path_stats')
            for name,rows in phases:
                ms=[];start=time.perf_counter()
                for speaker,q in rows:
                    t=time.perf_counter();v=p.ask(q,0,speaker);ms.append((time.perf_counter()-t)*1000)
                    if mode=='off':reference.append(v)
                    else:assert v==reference[cursor],(mode,name,cursor)
                    cursor+=1
                stats=p.q('path_stats');times+=ms
                a.emit(event='phase',mode=mode,phase=name,n=len(rows),hits=stats['hits']-prev['hits'],searches=stats['searches']-prev['searches'],median_ms=statistics.median(ms),wall_ms=(time.perf_counter()-start)*1000)
                prev=stats
            row=dict(mode=mode,n=cursor,median_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*len(times))],sum_ms=sum(times),**p.q('path_stats'),**a.ram(p.p.pid))
            a.emit(event='summary',**row);summary.append(row)
        finally:p.close()
    # Independent state transitions: paths are scoped to immutable index
    # instances. They may not survive an observation, correction, removal
    # or scope switch that changes the indexed memory.
    os.environ['AXON_PATH_MODE']='adaptive';p=a.Process(scope=1)
    try:
        p.observe('a','The rare safety phrase is quartz beacon.',2,'Ada')
        p.observe('b','A totally different fact concerns lavender.',3,'Bea')
        for _ in range(4):assert p.ask('quartz beacon',2)['turns'][0]['id']=='a'
        assert p.q('path_stats')['hits']==2
        assert p.q('revise',id='a',text='The rare safety phrase is copper signal.')['ok']
        r=p.ask('quartz beacon',2);assert all('quartz beacon' not in t['text'] for t in r.get('turns',[]))
        assert p.q('path_stats')['hits']==0
        for _ in range(4):assert p.ask('copper signal',2)['turns'][0]['id']=='a'
        assert p.q('retract',id='a')['ok'];assert p.ask('copper signal',2)['kind']=='unknown'
        assert p.ask('lavender',3)['turns'][0]['id']=='b'
        assert p.ask('lavender',2)['kind']=='unknown'
        assert p.q('snapshot')['turns'][0]['id']=='b'
        a.emit(event='invalidation',revision=True,retraction=True,scope=True,canonical_retention=True)
    finally:p.close()
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    a.emit(event='complete',conversation=sid,queries=len(trace),comparisons=(len(summary)-1)*len(trace),protocol_sha=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest())
if __name__=='__main__':main()
