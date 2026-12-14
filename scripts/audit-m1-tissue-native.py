"""Full native parity on BATS/MATS and matched local Qwen comparison.

Native rank is calculated on demand; no test sources or labels are loaded
by the native process. Qwen receives the same calibration pairs.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import socket
import statistics
import subprocess
import sys
import time

def load(name,file):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
llm=load('llm','audit-m1-local-llm.py');base=load('base','audit-m1-digested-vs-qwen.py')
ROOT=Path('.axon-memory/m1-relational-tissue-20261214');OPEN='--open' in sys.argv;OUT=ROOT/('native-open-clean' if OPEN else 'native');SOURCE=ROOT/('open-composition-clean' if OPEN else 'composition')
def main():
    OUT.mkdir(exist_ok=False);model=ROOT/'tissue.axti';assert hashlib.sha256(model.read_bytes()).hexdigest()=='994a6bc21f650360c1c8074503c88b1af7b09a6424d83655dd1e0f6b03920555'
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/relational_tissue_probe.exe'
    samples=[]
    for lang in ('en','es'):
        program=SOURCE/f'{lang}-programs.json';rules=json.loads(program.read_text(encoding='utf-8'));rows=json.loads((SOURCE/f'{lang}-records.json').read_text(encoding='utf-8'));times=[];correct=0;start=time.perf_counter()
        p=subprocess.Popen([str(exe),str(model.resolve()),str(program.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
        try:
            assert p.stdout.readline().strip()=='READY';startup=(time.perf_counter()-start)*1000
            def query(s):p.stdin.write(s+'\n');p.stdin.flush();return p.stdout.readline().strip()
            groups={}
            for r in rows:groups.setdefault(r['relation'],[]).append(r)
            rng=random.Random(20261214)
            for key,group in groups.items():
                assert query('/reset')=='RESET'
                selected={r['word'] for r in rng.sample(group,min(2,len(group)))}
                for i,r in enumerate(group):
                    t=time.perf_counter();v=query((key if i==0 else '')+'\t'+r['word']);ms=(time.perf_counter()-t)*1000;times.append(ms)
                    assert v==('CANDIDATES\t'+' '.join(r['predicted']) if r['predicted'] else 'UNKNOWN'),(key,r['word'],v,r['predicted'])
                    answer=r['predicted'][0] if r['predicted'] else None;correct+=answer in r['expected']
                    if r['word'] in selected:samples.append(dict(language=lang,relation=key,examples=rules[key]['examples'],word=r['word'],expected=r['expected'],axon=answer,axon_correct=answer in r['expected'],axon_ms=ms))
            assert query('/reset')=='RESET' and query('\t'+rows[0]['word'])=='UNKNOWN'
            llm.emit(event='native',language=lang,n=len(rows),parity=len(rows),correct=correct,median_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*len(times))],startup_ms=startup,model_bytes=model.stat().st_size,program_bytes=program.stat().st_size,**llm.audit.ram(p.pid))
        finally:
            if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
        assert p.returncode==0
    (OUT/'protocol.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf-8')
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    exe=next((llm.ROOT/'llama').rglob('llama-server.exe'));weights=llm.ROOT/'Qwen3-0.6B-Q8_0.gguf'
    with weights.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
    with (OUT/'server.log').open('x',encoding='utf-8') as log:
        start=time.perf_counter();p=subprocess.Popen([str(exe.resolve()),'-m',str(weights.resolve()),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','4','-tb','4','-c','4096','-np','1'],stdout=log,stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('server exited')
                try:
                    if llm.request(port,'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.25)
            else:raise RuntimeError('health timeout')
            startup=(time.perf_counter()-start)*1000;cpu=base.cpu_seconds(p.pid)
            for r in samples:
                prompt='Complete the analogy pairs.\n'+'\n'.join(a+' -> '+b for a,b in r['examples'])+'\n'+r['word']+' ->'
                t=time.perf_counter();v=llm.request(port,'completion',dict(prompt=prompt,n_predict=16,temperature=0,cache_prompt=True,stop=['\n','<|im_end|>']));r['qwen_ms']=(time.perf_counter()-t)*1000;r['qwen']=v['content'].strip();r['qwen_correct']=r['qwen'].casefold().strip(' .!?') in r['expected'];llm.emit(event='comparison',**r)
            llm.emit(event='qwen_process',startup_ms=startup,cpu_seconds=base.cpu_seconds(p.pid)-cpu,artifact_bytes=weights.stat().st_size,**llm.audit.ram(p.pid))
        finally:p.terminate();p.wait(timeout=15)
    for lang in ('en','es','all'):
        a=[r for r in samples if lang=='all' or r['language']==lang]
        llm.emit(event='summary',language=lang,n=len(a),axon=sum(r['axon_correct'] for r in a),qwen=sum(r['qwen_correct'] for r in a),axon_median_ms=statistics.median(r['axon_ms'] for r in a),qwen_median_ms=statistics.median(r['qwen_ms'] for r in a))
    (OUT/'records.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
