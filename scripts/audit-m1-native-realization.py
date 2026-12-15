"""Native realization parity on consumed SLOG, plus text roundtrip.

Input is either a gold graph (isolated generator evaluation) or the actual
v4 parser proposal (end-to-end). The latter is scored against gold graphs,
not just agreement with itself. No reference sentence enters the generator.
"""
import hashlib,importlib.util,json,statistics,subprocess,time,random
from pathlib import Path
s=importlib.util.spec_from_file_location('export',Path(__file__).with_name('export-m1-realization.py'));e=importlib.util.module_from_spec(s);s.loader.exec_module(e);a=e.a;ROOT=e.ROOT
BIN=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples'
class Process:
    def __init__(self,exe,model,*args):
        self.p=subprocess.Popen([str(BIN/exe),str(model.resolve()),*map(str,args)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1);assert self.p.stdout.readline().strip()=='READY',self.p.poll()
    def q(self,text):
        self.p.stdin.write(text+'\n');self.p.stdin.flush();s=self.p.stdout.readline();assert s,self.p.poll();return json.loads(s)
    def close(self):
        if self.p.poll() is None:self.p.stdin.write('/exit\n');self.p.stdin.flush();self.p.wait(timeout=10)
        assert self.p.returncode==0,self.p.stderr.read()
def canon(g):
    if g is None:return None
    c=a.z.canonical({int(i):tuple(v) for i,v in g['lexicon'].items()},frozenset(tuple(v) for v in g['edges']));return c[:2] if c else None
def main():
    out=ROOT/'native-realization-v1.json';assert not out.exists();model=ROOT/'realizer.axrl.json';assert hashlib.sha256(model.read_bytes()).hexdigest()=='28a544ef4b4cf5291eb85ed90d07c7cd8d627394e7a103835ee2946f807c932b';lex,parser,pp,rc,bank,reverse=e.acquire();p=Process('realization_probe.exe',model);q=Process('semantic_graph_probe.exe',ROOT/'graphs-v4.axcg.json');results=[]
    try:
        for split,file in [('test','test'),('gen','generalization_sets.zip')]:
            rows=a.e.b.read(file);parity=emitted=exact=roundtrip=e2e_emitted=e2e_correct=0;times=[];renamed=0
            for i,(text,lf,_) in enumerate(rows):
                _,l,g=a.e.b.graph(text,lf);gold=a.z.canonical(l,g);expected=a.realize(l,g,bank,reverse);data=dict(lexicon=l,edges=sorted(g));t=time.perf_counter_ns();got=p.q(json.dumps(data));times.append((time.perf_counter_ns()-t)/1000);assert got==expected,(text,expected,got);parity+=1
                if i%31==0:
                    keys=list(l);permuted=keys.copy();random.Random(74181).shuffle(permuted);r=dict(zip(keys,permuted));changed=dict(lexicon={r[k]:v for k,v in l.items()},edges=sorted((r[x],role,-1 if y<0 else r[y]) for x,role,y in g));assert p.q(json.dumps(changed))==got;renamed+=1
                if got is not None:
                    emitted+=1;exact+=got==text;roundtrip+=gold is not None and canon(q.q(got))==gold[:2]
                interpreted=q.q(text)
                if interpreted is not None:
                    generated=p.q(json.dumps(interpreted))
                    if generated is not None:e2e_emitted+=1;e2e_correct+=gold is not None and canon(q.q(generated))==gold[:2]
            r=dict(split=split,n=len(rows),parity=parity,renamed=renamed,emitted=emitted,exact=exact,roundtrip=roundtrip,e2e_emitted=e2e_emitted,e2e_gold=e2e_correct,median_us=statistics.median(times),p95_us=sorted(times)[int(.95*len(times))]);results.append(r);print(json.dumps(r),flush=True)
    finally:p.close();q.close()
    with out.open('x',encoding='utf8') as f:json.dump(results,f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
