"""Parity of compact student on all held-out pairs; no Qwen process."""
import hashlib,json,statistics,subprocess,time
from pathlib import Path
ROOT=Path('.axon-memory/m1-contextual-assimilation-v1')
EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/contextual_tissue_probe.exe'
def main():
    out=ROOT/'native.json';assert not out.exists();campaign=json.loads((ROOT/'campaign.json').read_bytes());model=ROOT/'student.axct';assert hashlib.sha256(model.read_bytes()).hexdigest()==campaign['summary']['artifact_sha256']
    p=subprocess.Popen([str(EXE),str(model.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1);times=[];errors=[]
    try:
        assert p.stdout.readline().strip()=='READY'
        for r in campaign['records']:
            t=time.perf_counter_ns();p.stdin.write(json.dumps([r['a'],r['b']])+'\n');p.stdin.flush();v=json.loads(p.stdout.readline());times.append((time.perf_counter_ns()-t)/1000);assert v is not None;errors.append(abs(v-r['student']))
        assert max(errors)<2e-6,max(errors)
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
        assert p.returncode==0,p.stderr.read()
    result=dict(pairs=len(errors),max_error=max(errors),median_us=statistics.median(times),p95_us=sorted(times)[int(.95*len(times))]);out.write_text(json.dumps(result,separators=(',',':')),encoding='utf8');print(json.dumps(result),flush=True);print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
