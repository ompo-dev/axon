"""Compare frozen Rust graph bank to Python on all 24,000 test inputs."""
import importlib.util,json,hashlib,subprocess,statistics,time,sys
from pathlib import Path
s=importlib.util.spec_from_file_location('graphs',Path(__file__).with_name('audit-m1-cogs-graphs.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT
EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/semantic_graph_probe.exe'
def main():
    v2='--v2' in sys.argv
    suffix=('-v2' if v2 else '')+('-compat-v3' if '--compat-v3' in sys.argv else '')
    out=ROOT/('native'+suffix+'.json');assert not out.exists();model=ROOT/('graphs-v2.axcg.json' if v2 else 'graphs.axcg.json');assert hashlib.sha256(model.read_bytes()).hexdigest()==('6fac62339169e2213bb91a5340e2083b71daa8562e597af75af0a7b4857392e6' if v2 else 'ec20563a782a01f025711dfe50510d174a22634cb784657dbc225262c84dd3b4')
    lex,data=a.acquire(a.load('train'));a.LITERALS.update(w for words,l,g in data for i,w in enumerate(words) if i not in l);bank=a.fit(lex,data)
    if v2:
        s=importlib.util.spec_from_file_location('reduction',Path(__file__).with_name('audit-m1-cogs-reduction.py'));reduction=importlib.util.module_from_spec(s);s.loader.exec_module(reduction);reduction.a.LITERALS.update(a.LITERALS);rules=reduction.acquire(lex,data)
    p=subprocess.Popen([str(EXE),str(model.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
    results=[]
    try:
        ready=p.stdout.readline().strip();assert ready=='READY',(ready,p.poll(),p.stderr.read() if p.poll() is not None else '')
        for split in ('test','gen'):
            rows=a.load(split);parity=correct=emitted=0;times=[]
            for text,lf,_ in rows:
                pred=reduction.predict(text,lex,bank,rules,'reduce') if v2 else a.predict(text,lex,bank,'local',6,False)
                t=time.perf_counter_ns();p.stdin.write(text+'\n');p.stdin.flush();s=p.stdout.readline();times.append((time.perf_counter_ns()-t)/1000);assert s,p.poll()
                got=json.loads(s)
                if pred is None:assert got is None,(text,got)
                else:
                    assert got is not None,text;actual={int(k):tuple(v) for k,v in got['lexicon'].items()};edges=frozenset(tuple(v) for v in got['edges']);expected={i:lex[w] for i,w in enumerate(text.split()) if w in lex};assert edges==pred and actual==expected,(text,got,pred)
                    _,gold_lex,gold=a.graph(text,lf);emitted+=1;correct+=edges==gold and actual==gold_lex
                parity+=1
            r=dict(split=split,n=len(rows),parity=parity,correct=correct,emitted=emitted,median_us=statistics.median(times),p95_us=sorted(times)[int(.95*len(times))]);results.append(r);print(json.dumps(r),flush=True)
        for query in ('UnrecognizedTokenX sees Bob .',''):
            p.stdin.write(query+'\n');p.stdin.flush();assert json.loads(p.stdout.readline()) is None
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
        assert p.returncode==0,p.stderr.read()
    with out.open('x',encoding='utf8') as f:json.dump(results,f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
