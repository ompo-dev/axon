"""Historical prefix queries on independently generated relational worlds.

Event order is explicit, not inferred from natural language or dates.
The reference is a Python replay of corrected observations; the Rust
process receives only raw utterances and opaque event identifiers.
"""
import importlib.util
import json
from pathlib import Path
import random
import statistics
import time
import hashlib

spec=importlib.util.spec_from_file_location('integrated',Path(__file__).with_name('audit-m1-integrated-session.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
OUT=a.ROOT/'temporal-prefix-v1.json'


def main():
    assert not OUT.exists()
    g=json.loads(a.MODELS[1].read_text());p=a.Process();results=[]
    try:
        for seed in range(731201,731233):
            rng=random.Random(seed);p.q('reset');events=[]
            people=[f'person{seed}x{i}' for i in range(8)];places=[f'place{seed}x{i}' for i in range(11)]
            for i in range(48):
                e=rng.choice(people);v=rng.choice(places);id=f'event{i}'
                p.observe(id,a.render(rng.choice(g['explicit']),e,v));events.append((id,e,v))
            p.observe('foreign','futuremarker zzxyfuturereport',2,'other')
            def check(stage):
                before=p.q('stats')
                for _ in range(32):
                    i=rng.randrange(len(events));id=events[i][0];e=rng.choice(people)
                    truth={e:v for _,e,v in events[:i+1]};q=a.render(g['question'],e)
                    t=time.perf_counter_ns();r=p.q('ask_at',cutoff=id,scope=1,speaker='',question=q,k=10);us=(time.perf_counter_ns()-t)/1000
                    if e in truth:
                        ok=r['kind']=='derived' and r['value']==truth[e] and r['observations']==[x[0] for x in events[:i+1]]
                    else:ok=r['kind']=='unknown' and r['reason']=='insufficient_state'
                    results.append(dict(seed=seed,stage=stage,correct=ok,us=us));assert ok,(seed,stage,id,r)
                assert p.q('stats')==before
                assert not p.q('ask_at',cutoff=events[-1][0],scope=2,speaker='',question='zzxyfuturereport',k=10).get('turns')
                assert p.q('ask_at',cutoff='missing',scope=1,speaker='',question='x',k=10)['reason']=='unknown_cutoff'
            check('initial')
            i=rng.randrange(1,len(events)-1);id,e,_=events[i];v=rng.choice(places)
            assert p.q('revise',id=id,text=a.render(g['explicit'][0],e,v))['ok'];events[i]=(id,e,v)
            check('revision')
            i=rng.randrange(1,len(events)-1);id,_,_=events.pop(i)
            assert p.q('retract',id=id)['ok'];assert p.q('ask_at',cutoff=id,scope=1,speaker='',question='x',k=10)['reason']=='unknown_cutoff'
            check('retraction')
            truth={e:v for _,e,v in events};assert p.ask(a.render(g['question'],events[-1][1]))['value']==truth[events[-1][1]]
            if seed%8==0:print('world',seed,flush=True)
    finally:p.close()
    with OUT.open('x',encoding='utf8') as f:json.dump(results,f,separators=(',',':'))
    print(json.dumps(dict(worlds=32,n=len(results),correct=sum(r['correct'] for r in results),median_us=statistics.median(r['us'] for r in results),sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())),flush=True)


if __name__=='__main__':main()
