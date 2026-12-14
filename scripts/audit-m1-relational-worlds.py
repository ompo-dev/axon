"""Fresh randomized interleaved sessions with an independent history oracle.

Surface forms are drawn from the frozen acquired grammar. The oracle uses
full per-object location histories, not the runtime's compressed predecessor
map. Novel entities and longer histories test state generalization, not open
language. No model changes are made after the seeds are chosen.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import subprocess
import time

spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('audit-m1-relational-event-native.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ROOT=a.ROOT;OUT=ROOT/'relations-v2/worlds'

def render(p,e,v='',r=''):
    return ' '.join({'@entity':e,'@value':v,'@receiver':r}.get(x,x) for x in p)

def main():
    OUT.mkdir(exist_ok=False);parent=ROOT/'grammar.json';program=ROOT/'relations-v2/program.json'
    assert hashlib.sha256(program.read_bytes()).hexdigest()=='594760e6b4f4627fa43fb0f45d1b8c8696b91558e83c35fbffee2ad1e9184496'
    g=json.loads(parent.read_text());m=json.loads(program.read_text());forms={op:[p for p,o in zip(m['patterns'],m['ops']) if o==op] for op in (1,2,3)}
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/relational_event_probe.exe'
    p=subprocess.Popen([str(exe),str(parent.resolve()),str(program.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
    stats={k:[0,0,0] for k in ('person','object','chain','count','list','unknown')};times=[];records=[]
    try:
        assert p.stdout.readline().strip()=='READY'
        def query(s):
            p.stdin.write(s+'\n');p.stdin.flush();return p.stdout.readline().strip()
        def ask(k,q,expected):
            t=time.perf_counter();r=query('ASK\t'+q);times.append((time.perf_counter()-t)*1000)
            got=r.split('\t',1)[1] if r.startswith('RESULT\t') else None
            ok=got==expected;stats[k][0]+=1;stats[k][1]+=ok;stats[k][2]+=got is None
            records.append(dict(world=seed,step=step,kind=k,question=q,expected=expected,answer=got))
        for seed in range(83100,83132):
            rng=random.Random(seed);assert query('/reset')=='RESET';step=-1
            persons=[f'p{seed}x{i}' for i in range(8)];places=[f'l{seed}x{i}' for i in range(12)];objects=[f'o{seed}x{i}' for i in range(12)]
            location={};carrier={};fixed={};history={o:[] for o in objects}
            def loc(o):return location.get(carrier[o]) if o in carrier else fixed.get(o)
            def observe(s):
                assert query('OBS\t'+s)=='OK',s
                for o in objects:
                    v=loc(o)
                    if v is not None and (not history[o] or history[o][-1]!=v):history[o].append(v)
            for e in persons:
                v=rng.choice(places);location[e]=v;observe(render(rng.choice(g['explicit']),e,v))
            for step in range(160):
                op=rng.randrange(4);o=rng.choice(objects);e=rng.choice(persons)
                if op==0:
                    v=rng.choice(places);location[e]=v;observe(render(rng.choice(g['explicit']),e,v))
                elif op==1 or o not in carrier:
                    carrier[o]=e;fixed.pop(o,None);observe(render(rng.choice(forms[1]),e,o))
                elif op==2:
                    e=carrier.pop(o);fixed[o]=location[e];observe(render(rng.choice(forms[2]),e,o))
                else:
                    e=carrier[o];r=rng.choice([v for v in persons if v!=e]);carrier[o]=r;observe(render(rng.choice(forms[3]),e,o,r))
                e=rng.choice(persons);o=rng.choice(objects);v=rng.choice(places)
                ask('person',render(g['question'],e),location[e])
                ask('object',render(m['questions']['object'],o),loc(o))
                old=next((history[o][i-1] for i in range(len(history[o])-1,0,-1) if history[o][i]==v),None)
                ask('chain',render(m['questions']['chain'],o,v),old)
                held=sorted(x for x in carrier if carrier[x]==e)
                ask('list',render(m['questions']['list'],e),','.join(held) or m['empty'])
                ask('count',render(m['questions']['count'],e),m['count'].get(str(len(held))))
            # Out-of-domain event must not silently preserve a stale answer.
            assert query('OBS\tThis is an unrecognized event.')=='UNKNOWN'
            ask('unknown',render(g['question'],persons[0]),None)
        with (OUT/'records.json').open('x',encoding='utf-8') as f:json.dump(records,f,separators=(',',':'))
        a.llm.emit(event='fresh_worlds',worlds=32,events=32*(8+160),queries=len(records),stats=stats,median_ask_ms=statistics.median(times),p95_ask_ms=sorted(times)[int(.95*len(times))],records_sha=hashlib.sha256((OUT/'records.json').read_bytes()).hexdigest(),**a.llm.audit.ram(p.pid))
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
    assert p.returncode==0
    assert all(n==ok for n,ok,_ in stats.values())
if __name__=='__main__':main()
