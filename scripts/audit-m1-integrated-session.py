"""Unify previously validated capabilities; independently exercise mutation,
scope isolation and restart. The inherited benchmarks are already consumed.
No teacher model or QA label is loaded by the native process.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

def load(name,path):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(path));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=load('natural','audit-m1-natural-dialogue.py')
ram=load('process','audit-m1-sensory-native-process.py').ram
ROOT=Path('.axon-memory/m1-babi-state-20261214')
OUT=ROOT/('integrated-graph-retention' if '--graph-retention' in sys.argv else 'integrated-retest' if '--retest' in sys.argv else 'integrated')
EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/integrated_session_probe.exe'
MODELS=[a.t.ROOT/'tissue.axti',ROOT/'grammar.json',ROOT/'relations-v2/program.json',ROOT/'projections/program.json']
def emit(**v):print(json.dumps(v),flush=True)
class Process:
    def __init__(self,snapshot=None,scope=1):
        start=time.perf_counter()
        self.p=subprocess.Popen([str(EXE),*[str(x.resolve()) for x in MODELS],str(scope),*([str(snapshot.resolve())] if snapshot else [])],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
        assert self.p.stdout.readline().strip()=='READY';self.startup=(time.perf_counter()-start)*1000
    def q(self,op,**v):
        self.p.stdin.write(json.dumps(dict(op=op,**v),ensure_ascii=False)+'\n');self.p.stdin.flush()
        s=self.p.stdout.readline();assert s,(op,self.p.poll());return json.loads(s)
    def observe(self,id,text,session=1,speaker='narrator'):
        assert self.q('observe',turn=dict(id=id,session=session,speaker=speaker,text=text,date='2026-01-01'))=={'ok':True}
    def ask(self,q,scope=1,speaker='',k=10):return self.q('ask',scope=scope,speaker=speaker,question=q,k=k)
    def close(self):
        if self.p.poll() is None:self.p.stdin.write('{"op":"exit"}\n');self.p.stdin.flush();self.p.wait(timeout=10)
        assert self.p.returncode==0
def render(p,e='',v='',r=''):
    return ' '.join({'@entity':e,'@value':v,'@receiver':r}.get(w,w) for w in p)
def main():
    OUT.mkdir(exist_ok=False)
    g=json.loads(MODELS[1].read_text());m=json.loads(MODELS[2].read_text());forms={o:[p for p,k in zip(m['patterns'],m['ops']) if k==o] for o in (1,2,3)}
    p=Process();records=[];lat=[];n=0
    try:
        # Replays preserve every earlier exact result in the unified path.
        old=json.loads((ROOT/'relations-v2/records.json').read_text())
        earlier=json.loads((ROOT/'records.json').read_text())
        cases=old+[r[v] for r in earlier for v in ('original','renamed')]
        for r in cases:
            assert p.q('reset')=={'ok':True};start=time.perf_counter()
            for i,s in enumerate(r['passage'].splitlines()):p.observe(str(i),s)
            v=p.ask(r['question']);lat.append((time.perf_counter()-start)*1000)
            assert v['kind']=='derived',(r['question'],v)
            expected=r['answer'];got=v['value'];assert got==expected or r.get('kind')=='list' and set(got.split(','))==set(expected.split(',')),(r['question'],got,expected)
            assert v['observations']==[str(i) for i in range(len(r['passage'].splitlines()))];n+=1
        emit(event='retention',n=n,correct=n,median_end_to_end_ms=statistics.median(lat),p95_ms=sorted(lat)[int(.95*len(lat))],**ram(p.p.pid))
        # New worlds: independently track current entity state and historical
        # revision semantics by replaying a Python dict, not the Rust engine.
        checks=0;cache_times=[]
        for seed in range(92700,92716):
            rng=random.Random(seed);p.q('reset');events=[];people=[f'e{seed}x{i}' for i in range(6)];places=[f'l{seed}x{i}' for i in range(8)]
            def check():
                nonlocal checks
                truth=dict((e,v) for _,e,v in events)
                for e in people:
                    ans=p.ask(render(g['question'],e))
                    assert (ans.get('value')==truth[e] and ans['kind']=='derived') if e in truth else ans['kind']=='unknown'
                    checks+=1
            for i in range(64):
                e=rng.choice(people);v=rng.choice(places);id=f'id{i}';p.observe(id,render(rng.choice(g['explicit']),e,v));events.append((id,e,v));check()
                if i%8==7:
                    j=rng.randrange(len(events));id,e,v=events[j];new=rng.choice(places)
                    assert p.q('revise',id=id,text=render(g['explicit'][0],e,new))['ok'];events[j]=(id,e,new);check()
                    j=rng.randrange(len(events));id,_,_=events.pop(j);assert p.q('retract',id=id)['ok'];check()
            # An unknown event blocks reasoning, yet remains retrievable.
            p.observe('bad','Unrecognized statement with a rare marker qxzarchive.')
            assert p.ask(render(g['question'],people[0]))['reason']=='uninterpreted_observation'
            assert p.ask('qxzarchive')['kind']=='evidence'
            assert p.q('retract',id='bad')['ok'];check()
            p.observe('foreign','Unique external marker zqxexternal.',2,'other')
            assert p.ask('zqxexternal',2)['kind']=='evidence'
            assert all(t['session']==1 for t in p.ask('zqxexternal',1).get('turns',[]))
            # Reject duplicate IDs without invalidating a successful cached view.
            before=p.q('stats')
            assert not p.q('observe',turn=dict(id='foreign',session=2,speaker='x',text='duplicate',date='2026-01-01'))['ok']
            assert p.q('stats')==before
        emit(event='revisions',worlds=16,checks=checks,correct=checks)
        # Persistence: rebuild from canonical snapshot, not hidden runtime state.
        p.q('reset')
        p.observe('move',render(g['explicit'][0],'alpha','first'))
        p.observe('move2',render(g['explicit'][0],'beta','second'))
        p.observe('hold',render(forms[1][0],'alpha','objectx'))
        p.observe('give',render(forms[3][0],'alpha','objectx','beta'))
        p.observe('extra','A favorite fruit is pineapple.',2,'other')
        q=render(m['questions']['object'],'objectx');assert p.ask(q)['value']=='second'
        p.ask('pineapple',2);before=p.q('stats')
        for _ in range(256):
            t=time.perf_counter();assert p.ask('pineapple',2)['turns'][0]['id']=='extra';cache_times.append((time.perf_counter()-t)*1000)
        assert p.q('stats')==before
        snapshot=OUT/'snapshot.json';snapshot.write_text(json.dumps(p.q('snapshot'),ensure_ascii=False,separators=(',',':')),encoding='utf8')
        restored=Process(snapshot)
        try:
            assert restored.ask(q)==p.ask(q);assert restored.ask('pineapple',2)==p.ask('pineapple',2)
            assert restored.q('revise',id='move2',text=render(g['explicit'][0],'beta','third'))['ok'];assert restored.ask(q)['value']=='third'
            assert restored.q('retract',id='extra')['ok'];assert restored.ask('pineapple',2)['kind']=='unknown'
            assert restored.q('retract',id='give')['ok'];assert restored.ask(q)['value']=='first'
        finally:restored.close()
        emit(event='restart',success=True,snapshot_bytes=snapshot.stat().st_size,sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),cache_queries=len(cache_times),cache_median_ms=statistics.median(cache_times),index_builds=before['index_builds'])
    finally:p.close()
    # Full natural benchmark through the same runtime, global scope explicitly
    # selected for the same user's conversation. No grammar on natural turns.
    gold=json.loads((a.ROOT/'native/records.json').read_text(encoding='utf8'));lookup={(r['conversation'],r['index'],r['style']):r for r in gold}
    n=parity=all5=0;lat=[];peaks=[]
    for conv in a.load('conv.json'):
        sid=conv['sample_id']
        if sid in a.DEV:continue
        snap=a.ROOT/'native'/(sid+'.json');p=Process(snap,scope=4294967295);local=0
        try:
            for j,r in enumerate(conv['qa']):
                for style,(field,speaker) in a.STYLES.items():
                    ref=lookup.get((sid,j,style))
                    if ref is None:continue
                    t=time.perf_counter();v=p.ask(r[field],0,r.get(speaker) or '');lat.append((time.perf_counter()-t)*1000)
                    ids=[t['id'] for t in v.get('turns',[])];n+=1;local+=1;parity+=ids==ref['native'];all5+=set(ref['gold'])<=set(ids[:5])
            assert p.q('stats')['index_builds']==1;peaks.append(ram(p.p.pid));emit(event='natural_conversation',id=sid,n=local,**peaks[-1])
        finally:p.close()
    emit(event='natural',n=n,rank_parity=parity,all5=all5,median_ms=statistics.median(lat),p95_ms=sorted(lat)[int(.95*len(lat))])
    assert n==parity==len(gold)
if __name__=='__main__':main()
