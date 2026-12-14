"""Native conditional proposals and matched Qwen control.

No gold enters the native process. The Qwen comparison supplies the same
labelled seed pairs and predicate, asks for a single word. It measures
one accepted ConceptNet object, not every semantically valid answer.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import socket
import statistics
import subprocess
import time

def module(name,path):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(path));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=module('directed','audit-m1-directed-digestion.py')
llm=module('llm','audit-m1-local-llm.py')
ROOT=a.ROOT/'conditional';OUT=ROOT/'native'
def main():
    OUT.mkdir(exist_ok=False);program=ROOT/'programs.json';tissue=a.t.ROOT/'tissue.axti'
    assert hashlib.sha256(program.read_bytes()).hexdigest()=='ec3535030de976a8a5f37888a2b202209b448c258ff14627b8f230b125e19117'
    assert hashlib.sha256(tissue.read_bytes()).hexdigest()=='994a6bc21f650360c1c8074503c88b1af7b09a6424d83655dd1e0f6b03920555'
    records=json.loads((ROOT/'records.json').read_text(encoding='utf8'));examples=json.loads(program.read_text(encoding='utf8'))
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/conditional_relation_probe.exe'
    start=time.perf_counter();p=subprocess.Popen([str(exe),str(tissue.resolve()),str(program.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
    totals={k:dict(top1=0,top5=0,exact_rank=0,exact_set=0,ms=[]) for k in ('conditional','selected')}
    try:
        assert p.stdout.readline().strip()=='READY';startup=(time.perf_counter()-start)*1000
        def q(s):p.stdin.write(s+'\n');p.stdin.flush();return p.stdout.readline().strip()
        for r in records:
            for mode,d in totals.items():
                t=time.perf_counter();v=q(mode+':'+r['predicate']+'\t'+r['subject']);d['ms'].append((time.perf_counter()-t)*1000)
                assert v.startswith('CANDIDATES\t'),v
                got=v.split('\t',1)[1].split();assert len(got)==len(set(got))==5 and r['subject'] not in got
                r['native_'+mode]=got
                d['top1']+=got[0] in r['gold'];d['top5']+=bool(set(got)&set(r['gold']));d['exact_rank']+=got==r[mode];d['exact_set']+=set(got)==set(r[mode])
        assert q('conditional:IsA\tzzzzaxunknownzz')=='UNKNOWN'
        for k,d in totals.items():
            ms=d.pop('ms');a.emit(event='native',mode=k,n=len(records),median_ms=statistics.median(ms),p95_ms=sorted(ms)[int(.95*len(ms))],**d)
        a.emit(event='native_process',startup_ms=startup,artifact_bytes=program.stat().st_size+tissue.stat().st_size,**llm.audit.ram(p.pid))
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
    assert p.returncode==0
    (OUT/'records.json').write_text(json.dumps(records,separators=(',',':')),encoding='utf8')
    rng=random.Random(84391);groups={k:[r for r in records if r['predicate']==k] for k in examples};sample=[r for k,g in groups.items() for r in rng.sample(g,3)]
    (OUT/'protocol.json').write_text(json.dumps(sample,indent=2),encoding='utf8')
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    exe=next((llm.ROOT/'llama').rglob('llama-server.exe'));weights=llm.ROOT/'Qwen3-0.6B-Q8_0.gguf'
    with weights.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.a.SHA
    with (OUT/'server.log').open('x',encoding='utf8') as log:
        start=time.perf_counter();p=subprocess.Popen([str(exe.resolve()),'-m',str(weights.resolve()),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','4','-tb','4','-c','4096','-np','1'],stdout=log,stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('server exited')
                try:
                    if llm.request(port,'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.25)
            else:raise RuntimeError('server timeout')
            startup=(time.perf_counter()-start)*1000
            for r in sample:
                pred=r['predicate'];pairs=examples[pred]['examples']
                prompt='Complete the relation with one English word. Examples:\n'+''.join(f'{x} | {pred} | {y}\n' for x,ys in pairs for y in ys)+f'{r["subject"]} | {pred} |'
                t=time.perf_counter();v=llm.request(port,'completion',dict(prompt=prompt,n_predict=16,temperature=0,cache_prompt=True,stop=['\n','<|im_end|>']));r['qwen_ms']=(time.perf_counter()-t)*1000
                r['qwen']=v['content'].strip();match=re.search(r'[^\W\d_]+',r['qwen'].casefold());r['qwen_first']=match[0] if match else ''
                r['qwen_correct']=r['qwen'].casefold().strip(' .!?') in r['gold'];r['qwen_first_correct']=r['qwen_first'] in r['gold']
                a.emit(event='comparison',predicate=pred,subject=r['subject'],gold=r['gold'],axon=r['native_selected'][0],qwen=r['qwen'],qwen_ms=r['qwen_ms'])
            a.emit(event='qwen_process',startup_ms=startup,**llm.audit.ram(p.pid))
        finally:p.terminate();p.wait(timeout=15)
    a.emit(event='matched',n=len(sample),axon_top1=sum(r['native_selected'][0] in r['gold'] for r in sample),axon_top5=sum(bool(set(r['native_selected'])&set(r['gold'])) for r in sample),qwen_strict=sum(r['qwen_correct'] for r in sample),qwen_first=sum(r['qwen_first_correct'] for r in sample),qwen_median_ms=statistics.median(r['qwen_ms'] for r in sample))
    (OUT/'comparison.json').write_text(json.dumps(sample,indent=2),encoding='utf8')
if __name__=='__main__':main()
