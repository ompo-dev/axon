"""Measure the native serving process, on the same 16 commands as Qwen."""
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import time

spec=importlib.util.spec_from_file_location('control',Path(__file__).with_name('audit-m1-sensory-native-process.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ROOT=Path('.axon-memory/m1-compositional-language-20261214')

def main():
    rows=[v for line in Path('.axon-memory/m1-compositional-llm-20261214.log').read_text().splitlines() if line.startswith('{') and (v:=json.loads(line))['event']=='test'];assert len(rows)==16
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/compositional_language_probe.exe';model=ROOT/'opposite_right-model-analogical.json';times=[];correct=0;start=time.perf_counter()
    p=subprocess.Popen([str(exe),str(model.resolve()),'--serve'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
    try:
        assert p.stdout.readline().strip()=='READY';startup=(time.perf_counter()-start)*1000
        for row in rows:
            t=time.perf_counter();p.stdin.write(row['command']+'\n');p.stdin.flush();result=p.stdout.readline().rstrip('\n');times.append((time.perf_counter()-t)*1000);correct+=int(result=='RESULT\t'+row['expected'])
        p.stdin.write('unrecognized command\n');p.stdin.flush();assert p.stdout.readline().strip()=='ABSTAIN'
        assert correct==len(rows)
        print(json.dumps(dict(event='native_process',n=len(rows),correct=correct,median_ms=statistics.median(times),p95_ms=max(times),startup_ms=startup,model_bytes=model.stat().st_size,exe_bytes=exe.stat().st_size,**a.ram(p.pid))),flush=True)
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
    assert p.returncode==0

if __name__=='__main__':main()
