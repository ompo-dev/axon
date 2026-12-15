"""Native graph parity on all SLOG test/gen examples (consumed diagnostic)."""
import hashlib,importlib.util,json,statistics,subprocess,time,sys
from pathlib import Path
s=importlib.util.spec_from_file_location('export',Path(__file__).with_name('export-m1-slog-subgraphs.py'));e=importlib.util.module_from_spec(s);s.loader.exec_module(e)
ROOT=e.ROOT;EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/semantic_graph_probe.exe'
def main():
    v4='--v4' in sys.argv
    suffix='-v4' if v4 else '-v3'+('-compat-v4' if '--compat-v4' in sys.argv else '')
    out=ROOT/('native'+suffix+'.json');assert not out.exists();model=ROOT/('graphs-v4.axcg.json' if v4 else 'graphs-v3.axcg.json');assert hashlib.sha256(model.read_bytes()).hexdigest()==('8279368694236b35c609e3ebcc175a2a36212578455759827eb42abc504aab37' if v4 else '1aebb9b970b3b44cdab80945ef2c006d72f7480c9a70679329019813bf83aa17');lex,bank,pp,rc=e.acquire()
    if v4:
        s=importlib.util.spec_from_file_location('gap',Path(__file__).with_name('audit-m1-slog-gap.py'));gap=importlib.util.module_from_spec(s);s.loader.exec_module(gap);gap.e.a.LITERALS.update(e.a.LITERALS);gap.e.a.graph=gap.e.b.graph;_,data=gap.e.a.acquire(gap.e.b.read('train'));frames,types=gap.acquire(lex,data)
    p=subprocess.Popen([str(EXE),str(model.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
    results=[]
    try:
        ready=p.stdout.readline().strip();assert ready=='READY',(ready,p.poll(),p.stderr.read() if p.poll() is not None else '')
        for split,file in [('test','test'),('gen','generalization_sets.zip')]:
            rows=e.b.read(file);parity=correct=emitted=0;times=[]
            for text,lf,_ in rows:
                pred=gap.predict(text,lex,bank,pp,rc,frames,types,'nominal') if v4 else e.v.predict(text,lex,bank,pp,rc,'reduce')
                t=time.perf_counter_ns();p.stdin.write(text+'\n');p.stdin.flush();s=p.stdout.readline();times.append((time.perf_counter_ns()-t)/1000);assert s,p.poll();got=json.loads(s)
                if pred is None:assert got is None,(text,got)
                else:
                    assert got is not None,text;actual={int(k):tuple(v) for k,v in got['lexicon'].items()};edges=frozenset(tuple(v) for v in got['edges']);expected={i:lex[w] for i,w in enumerate(text.split()) if w in lex};assert edges==pred and actual==expected,(text,got,pred)
                    _,gold_lex,gold=e.b.graph(text,lf);emitted+=1;correct+=edges==gold and actual==gold_lex
                parity+=1
            result=dict(split=split,n=len(rows),parity=parity,correct=correct,emitted=emitted,median_us=statistics.median(times),p95_us=sorted(times)[int(.95*len(times))]);results.append(result);print(json.dumps(result),flush=True)
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
        assert p.returncode==0,p.stderr.read()
    with out.open('x',encoding='utf8') as f:json.dump(dict(artifact_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),results=results),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
