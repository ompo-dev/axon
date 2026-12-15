"""Audit the frozen projection program and distinguish ambiguous gold labels."""
import importlib.util
import json
import pathlib
import subprocess
import time
import sys
import statistics
spec=importlib.util.spec_from_file_location('p',pathlib.Path(__file__).with_name('audit-m1-event-projections.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
g=a.g;root=g.ROOT
def main():
    parent=root/'grammar.json';model=root/'relations-v2/program.json';proj=root/'projections/program.json'
    m=json.loads(model.read_text());p=json.loads(parent.read_text());rules=json.loads(proj.read_text())
    rows=g.load('triple-test');exe=pathlib.Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/relational_event_probe.exe'
    proc=subprocess.Popen([str(exe),str(parent.resolve()),str(model.resolve()),str(proj.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
    exact=ambiguous=covered=0;times=[];records=[]
    try:
        assert proc.stdout.readline().strip()=='READY'
        def q(s):proc.stdin.write(s+'\n');proc.stdin.flush();return proc.stdout.readline().strip()
        for r in rows:
            assert q('/reset')=='RESET'
            for s in r['passage'].splitlines():assert q('OBS\t'+s)=='OK',s
            t=time.perf_counter();v=q('PROJECT\t'+r['question']);times.append((time.perf_counter()-t)*1000)
            assert v.startswith('PROJECT\t'),v
            _,flag,ans=v.split('\t');w=g.words(r['question']);events=a.events(r,p,m);all_answers=set()
            for pat,(bound,out,last) in rules:
                if len(pat)==len(w) and all(x.startswith('@') or x==y for x,y in zip(pat,w)):
                    vals=[y for x,y in zip(pat,w) if x.startswith('@')]
                    all_answers.update(e[out] for e in events if all(e[i]==v for i,v in zip(bound,vals)))
                    assert ans==a.predict((bound,out,last),vals,events)
            assert int(flag)==int(len(all_answers)>1)
            assert q('ASK\t'+r['question'])==('UNKNOWN' if int(flag) else 'RESULT\t'+ans)
            exact+=ans==r['answer'];ambiguous+=int(flag);covered+=r['answer'] in all_answers
            records.append(dict(question=r['question'],gold=r['answer'],answer=ans,alternatives=sorted(all_answers)))
        print(json.dumps(dict(n=len(rows),exact=exact,ambiguous=ambiguous,gold_in_matching_events=covered,median_query_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*len(times))])),flush=True)
        with (root/'projections/native-final-records.json').open('x',encoding='utf-8') as f:json.dump(records,f)
        # Replay existing capabilities with projections enabled.
        count=correct=0
        old=json.loads((root/'relations-v2/records.json').read_text(encoding='utf-8'))
        old2=json.loads((root/'records.json').read_text(encoding='utf-8'))
        for r in old+[v[k] for v in old2 for k in ('original','renamed')]:
            assert q('/reset')=='RESET'
            for s in r['passage'].splitlines():assert q('OBS\t'+s)=='OK'
            result=q('ASK\t'+r['question']);answer=result.split('\t',1)[1] if result.startswith('RESULT\t') else None
            count+=1
            correct+=int(answer==r['answer'] or (r.get('kind')=='list' and answer is not None and set(answer.split(','))==set(r['answer'].split(','))))
        print(json.dumps(dict(event='retention',n=count,correct=correct)),flush=True)
        assert count==correct
    finally:
        if proc.poll() is None:proc.stdin.write('/exit\n');proc.stdin.flush();proc.wait(timeout=10)
    assert proc.returncode==0
if __name__=='__main__':main()
