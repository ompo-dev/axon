"""Audit acquired relational events and retention, then compare Qwen.

Native receives individual statements and questions; Qwen receives the
same text as a complete passage. The two have different training histories.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import socket
import statistics
import subprocess
import time

def module(name,file):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
llm=module('llm','audit-m1-local-llm.py');base=module('base','audit-m1-digested-vs-qwen.py')
ROOT=Path('.axon-memory/m1-babi-state-20261214');OUT=ROOT/'relations-v2/native'

def correct(kind,a,b):
    if a is None:return False
    a=a.casefold().strip(' .!?');b=b.casefold()
    if kind=='list':return {v.strip() for v in a.split(',')}==set(b.split(','))
    if kind=='count':
        labels={'0':'none','1':'one','2':'two','3':'three','zero':'none'}
        return labels.get(a,a)==b
    return a==b

def main():
    OUT.mkdir(exist_ok=False);parent=ROOT/'grammar.json';program=ROOT/'relations-v2/program.json'
    assert hashlib.sha256(parent.read_bytes()).hexdigest()=='b55f189ea80bf75e75a636545dc664e3e0b5f35e1f882e4df885b7df7582ee2e'
    assert hashlib.sha256(program.read_bytes()).hexdigest()=='594760e6b4f4627fa43fb0f45d1b8c8696b91558e83c35fbffee2ad1e9184496'
    rows=json.loads((ROOT/'relations-v2/records.json').read_text(encoding='utf-8'))
    old=json.loads((ROOT/'records.json').read_text(encoding='utf-8'))
    groups={k:[r for r in rows if r['kind']==k] for k in ('object','chain','count','list')}
    rng=random.Random(20261214)
    selected=[r for group in groups.values() for r in rng.sample(group,8)]
    selected_ids={(r['kind'],r['passage'],r['question']) for r in selected}
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/relational_event_probe.exe';start=time.perf_counter()
    p=subprocess.Popen([str(exe),str(parent.resolve()),str(program.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1);samples=[]
    try:
        assert p.stdout.readline().strip()=='READY';startup=(time.perf_counter()-start)*1000;cpu=base.cpu_seconds(p.pid)
        def query(s):p.stdin.write(s+'\n');p.stdin.flush();return p.stdout.readline().strip()
        def run(r):
            assert query('/reset')=='RESET';t=time.perf_counter()
            for s in r['passage'].splitlines():assert query('OBS\t'+s)=='OK',(s,r['question'])
            a=query('ASK\t'+r['question']);return (a.split('\t',1)[1] if a.startswith('RESULT\t') else None),(time.perf_counter()-t)*1000
        for k,group in groups.items():
            times=[];n=parity=0
            for r in group:
                a,ms=run(r);times.append(ms);ok=correct(k,a,r['answer']);n+=ok;parity+=correct(k,a,r['predicted'])
                if (k,r['passage'],r['question']) in selected_ids:samples.append(dict(kind=k,passage=r['passage'],question=r['question'],expected=r['answer'],axon=a,axon_correct=ok,axon_ms=ms))
            llm.emit(event='native',kind=k,n=len(group),correct=n,parity=parity,median_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*len(times))])
        # Retest old skills including renamed symbols, without relearning.
        n=ok=0
        for r in old:
            for variant in ('original','renamed'):
                row=r[variant];a,_=run(row);n+=1;ok+=a==row['answer']
        llm.emit(event='retention',n=n,correct=ok)
        llm.emit(event='native_process',startup_ms=startup,cpu_seconds=base.cpu_seconds(p.pid)-cpu,artifact_bytes=parent.stat().st_size+program.stat().st_size,**llm.audit.ram(p.pid))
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
                prompt='Read the story and answer the question with only the requested answer. For lists, separate items with commas.\n'+r['passage']+'\nQuestion: '+r['question']+'\nAnswer:'
                t=time.perf_counter();v=llm.request(port,'completion',dict(prompt=prompt,n_predict=32,temperature=0,cache_prompt=True,stop=['\n','<|im_end|>']));r['qwen_ms']=(time.perf_counter()-t)*1000;r['qwen']=v['content'].strip();r['qwen_correct']=correct(r['kind'],r['qwen'],r['expected']);llm.emit(event='comparison',**{k:v for k,v in r.items() if k!='passage'})
            llm.emit(event='qwen_process',startup_ms=startup,cpu_seconds=base.cpu_seconds(p.pid)-cpu,artifact_bytes=weights.stat().st_size,**llm.audit.ram(p.pid))
        finally:p.terminate();p.wait(timeout=15)
    for k in (*groups,'all'):
        a=[r for r in samples if k=='all' or r['kind']==k]
        llm.emit(event='summary',kind=k,n=len(a),axon=sum(r['axon_correct'] for r in a),qwen=sum(r['qwen_correct'] for r in a),axon_median_ms=statistics.median(r['axon_ms'] for r in a),qwen_median_ms=statistics.median(r['qwen_ms'] for r in a))
    (OUT/'records.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
