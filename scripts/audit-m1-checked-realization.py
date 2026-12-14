"""Parser -> generator -> consistency gate, plus durable report reformulation.

Consumed SLOG test/gen only. Correctness is evaluated against gold graphs;
the gate itself receives no gold. It does not correct a bad original parse.
"""
import hashlib,importlib.util,json,os,statistics,time
from pathlib import Path
s=importlib.util.spec_from_file_location('native',Path(__file__).with_name('audit-m1-native-realization.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT
def main():
    out=ROOT/'checked-realization-v1.json';assert not out.exists();parser=ROOT/'graphs-v4.axcg.json';realizer=ROOT/'realizer.axrl.json';assert hashlib.sha256(realizer.read_bytes()).hexdigest()=='28a544ef4b4cf5291eb85ed90d07c7cd8d627394e7a103835ee2946f807c932b'
    import subprocess
    p=subprocess.Popen([str(a.BIN/'realization_probe.exe'),str(realizer.resolve()),str(parser.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1);q=a.Process('semantic_graph_probe.exe',parser);results=[]
    try:
        assert p.stdout.readline().strip()=='READY'
        for split,file in [('test','test'),('gen','generalization_sets.zip')]:
            rows=a.a.e.b.read(file);emitted=correct=0;times=[]
            for text,lf,_ in rows:
                t=time.perf_counter_ns();p.stdin.write(text+'\n');p.stdin.flush();s=p.stdout.readline();times.append((time.perf_counter_ns()-t)/1000);assert s,p.poll();v=json.loads(s)
                if v is None:continue
                original=a.canon(q.q(text));generated=a.canon(q.q(v));assert original is not None and original==generated,(text,v);_,l,g=a.a.e.b.graph(text,lf);gold=a.a.z.canonical(l,g);emitted+=1;correct+=gold is not None and generated==gold[:2]
            r=dict(split=split,n=len(rows),emitted=emitted,correct=correct,wrong=emitted-correct,median_us=statistics.median(times),p95_us=sorted(times)[int(.95*len(times))]);results.append(r);print(json.dumps(r),flush=True)
        s=importlib.util.spec_from_file_location('integrated',Path(__file__).with_name('audit-m1-integrated-session.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);os.environ['AXON_GRAPH_PATH']=str(parser.resolve());os.environ['AXON_REALIZER_PATH']=str(realizer.resolve());session=m.Process(scope=9999);checks=0
        try:
            session.observe('a','Evelyn liked the clock.',speaker='alice');session.observe('b','Evelyn liked the cake.',session=2,speaker='bob')
            def ask(id,scope,speaker,expected):
                nonlocal checks
                v=session.q('reformulate',id=id,scope=scope,speaker=speaker)['text'];checks+=1
                if expected is None:assert v is None,(id,v)
                else:assert v is not None and a.canon(q.q(v))==a.canon(q.q(expected)),(id,v,expected)
            ask('a',1,'alice','Evelyn liked the clock .');ask('a',2,'alice',None);ask('a',1,'bob',None);ask('b',2,'bob','Evelyn liked the cake .');assert session.q('revise',id='a',text='Evelyn liked the cake.')=={'ok':True};ask('a',1,'alice','Evelyn liked the cake .')
            snap=ROOT/'realization-session-v1.json';assert not snap.exists();snap.write_text(json.dumps(session.q('snapshot'),separators=(',',':')),encoding='utf8');session.close();session=m.Process(snapshot=snap,scope=9999);ask('a',1,'alice','Evelyn liked the cake .');assert session.q('retract',id='a')=={'ok':True};ask('a',1,'alice',None);ask('b',2,'bob','Evelyn liked the cake .');session.q('reset');ask('b',2,'bob',None)
        finally:session.close()
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
        assert p.returncode==0,p.stderr.read();q.close()
    report=dict(results=results,session_checks=checks);out.write_text(json.dumps(report,separators=(',',':')),encoding='utf8');print(json.dumps(report),flush=True);print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
