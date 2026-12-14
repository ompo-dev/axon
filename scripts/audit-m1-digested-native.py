"""Compare the native graph with the frozen discrete Python artifact."""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import time

spec=importlib.util.spec_from_file_location('memory',Path(__file__).with_name('audit-m1-sensory-native-process.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ROOT=Path('.axon-memory/m1-weight-digestion-20261214')

def main():
    s=json.loads((ROOT/'digested.json').read_text(encoding='utf-8'));words=s['words'];edges=[set(v) for v in s['neighbors']];ids={w:i for i,w in enumerate(words)}
    model=ROOT/'relations.axdg';assert hashlib.sha256(model.read_bytes()).hexdigest()=='3eb6e4f97fb31a744821688d2cfef9d403367ff1e8e9a2301245195c63946862'
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/digested_knowledge_probe.exe';start=time.perf_counter()
    p=subprocess.Popen([str(exe),str(model.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
    try:
        assert p.stdout.readline().strip()=='READY\t8192\t250529';startup=(time.perf_counter()-start)*1000;times=[]
        for i in range(0,len(words),8):
            t=time.perf_counter();p.stdin.write(words[i]+'\n');p.stdin.flush();status,ns,value=p.stdout.readline().rstrip('\n').split('\t');times.append((time.perf_counter()-t)*1000)
            assert status=='CANDIDATES' and value.split()==[words[j] for j in s['neighbors'][i]]
        pairs=0
        for name in ('simlex999.txt','wordsim353.tsv'):
            for line in (ROOT/name).read_text(encoding='utf-8').splitlines():
                if not line.strip() or line.startswith('#'):continue
                x,y,_=line.split('\t');x=x.casefold();y=y.casefold()
                if x not in ids or y not in ids:continue
                i,j=ids[x],ids[y];u,v=edges[i],edges[j];expected=len(u&v)/len(u|v)+int(j in u)+int(i in v)
                p.stdin.write(x+'\t'+y+'\n');p.stdin.flush();status,score=p.stdout.readline().strip().split('\t');assert status=='SCORE' and abs(float(score)-expected)<1e-10;pairs+=1
        p.stdin.write('unknownzzzzzz\n');p.stdin.flush();assert p.stdout.readline().strip()=='UNKNOWN'
        print(json.dumps(dict(event='native',candidate_parity=len(times),score_parity=pairs,median_roundtrip_ms=statistics.median(times),p95_roundtrip_ms=sorted(times)[int(.95*len(times))],startup_ms=startup,model_bytes=model.stat().st_size,**a.ram(p.pid))),flush=True)
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
    assert p.returncode==0

if __name__=='__main__':main()
