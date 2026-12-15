"""Stateful graph reports, mutations, conflict and scope controls.

Reuses the consumed SLOG binding pairs. No expected answer enters runtime.
Independent scan oracle uses the previous single-evidence probe receipts.
Synthetic mutation stress is separate from open-domain dialogue claims.
"""
import hashlib,importlib.util,json,os,statistics,time,random,sys
from pathlib import Path
s=importlib.util.spec_from_file_location('integrated',Path(__file__).with_name('audit-m1-integrated-session.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=Path('.axon-memory/m1-slog-v1');MODEL=ROOT/'graphs-v4.axcg.json'

def main():
    suffix='-dedup' if '--dedup' in sys.argv else '-retest' if '--retest' in sys.argv else ''
    out=ROOT/('integrated-graphs-v1'+suffix+'.json');assert not out.exists();os.environ['AXON_GRAPH_PATH']=str(MODEL.resolve());assert hashlib.sha256(MODEL.read_bytes()).hexdigest()=='8279368694236b35c609e3ebcc175a2a36212578455759827eb42abc504aab37'
    rows=json.loads((ROOT/'graph-binding-v1.json').read_bytes())['records'];p=a.Process(scope=9999);times=[];checks=0
    def ask(question,scope=1,speaker='',expected=None,ids=None):
        nonlocal checks
        start=time.perf_counter_ns();v=p.ask(question,scope,speaker,k=1);times.append((time.perf_counter_ns()-start)/1000);checks+=1
        if expected is None:assert v['kind']!='graph_reported',(question,v)
        else:assert v['kind']=='graph_reported' and v['value']==expected and (ids is None or v['reports'][0][0]['id'] in ids),(question,v,expected)
        return v
    try:
        for r in rows:
            assert p.q('reset')=={'ok':True};p.observe('positive',r['statement']);ask(r['question'],expected=r['expected'] if r['correct'] else None,ids={'positive'});assert p.q('revise',id='positive',text=r['negative'])=={'ok':True};ask(r['question']);assert p.q('retract',id='positive')=={'ok':True};ask(r['question']);
        # Explicit collision of reports; speaker and session restrictions are
        # part of evidence scope, not merely retrieval ranking hints here.
        assert p.q('reset')=={'ok':True};q='What did Evelyn like ?';p.observe('a','Evelyn liked the clock .',speaker='alice');p.observe('b','Evelyn liked the cake .',speaker='bob');assert ask(q)['reason']=='conflicting_graph_reports';ask(q,speaker='alice',expected='clock',ids={'a'});ask(q,speaker='bob',expected='cake',ids={'b'});assert p.q('retract',id='b')=={'ok':True};p.observe('c','Evelyn liked the cake .',session=2);ask(q,expected='clock');ask(q,scope=2,expected='cake');assert ask(q,scope=0)['reason']=='conflicting_graph_reports';v=p.q('ask_at',cutoff='a',scope=0,speaker='',question=q,k=1);assert v['value']=='clock';checks+=1
        snap=ROOT/('graph-memory-snapshot-v1'+suffix+'.json');assert not snap.exists();snap.write_text(json.dumps(p.q('snapshot'),separators=(',',':')),encoding='utf8');p.close();p=a.Process(snapshot=snap,scope=9999);ask(q,expected='clock');ask(q,scope=2,expected='cake');assert ask(q,scope=0)['reason']=='conflicting_graph_reports'
        # Scale the same question among distractors, without duplicating its
        # answer. Measure actual checked candidates and total graph count.
        scale=[];rng=random.Random(771823)
        for n in (64,256,1024,2048):
            assert p.q('reset')=={'ok':True};p.observe('target','Evelyn liked the clock .');start=time.perf_counter()
            for i in range(n):
                r=rng.choice(rows);p.observe('d'+str(i),r['negative'],speaker='distractor')
            ingest_ms=(time.perf_counter()-start)*1000;before=p.q('graph_stats');sample=[]
            for _ in range(128):
                t=time.perf_counter_ns();ask(q,speaker='narrator',expected='clock');sample.append((time.perf_counter_ns()-t)/1000)
            after=p.q('graph_stats');scale.append(dict(n=n+1,graphs=after[0],keys=after[1],parse_attempts=after[2],checked=after[3]-before[3],ingest_ms=ingest_ms,median_us=statistics.median(sample)))
        # Dense collision bucket: 512 matching reports, then a conflicting
        # report beyond the top-k limit. No early success is permitted.
        dense=None
        if suffix:
            assert p.q('reset')=={'ok':True}
            for i in range(512):p.observe('a%04d'%i,'Evelyn liked the clock .')
            before=p.q('graph_stats');start=time.perf_counter_ns();ask(q,expected='clock');after=p.q('graph_stats');dense=dict(reports=512,checked=after[3]-before[3],median_single_us=(time.perf_counter_ns()-start)/1000)
            assert dense['checked']==(1 if suffix=='-dedup' else 512)
            p.observe('zz','Evelyn liked the cake .');assert ask(q)['reason']=='conflicting_graph_reports';assert p.q('revise',id='zz',text='Evelyn liked the clock .')=={'ok':True};ask(q,expected='clock');assert p.q('retract',id='zz')=={'ok':True};ask(q,expected='clock')
        if suffix=='-dedup':
            assert p.q('reset')=={'ok':True};p.observe('normal','Evelyn liked the clock.');ask('What did Evelyn like?',expected='clock',ids={'normal'});assert p.q('revise',id='normal',text='Evelyn liked the cake.')=={'ok':True};ask('What did Evelyn like?',expected='cake',ids={'normal'})
        result=dict(checks=checks,median_us=statistics.median(times),scale=scale,dense=dense);print(json.dumps(result),flush=True)
    finally:p.close()
    with out.open('x',encoding='utf8') as f:json.dump(result,f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
