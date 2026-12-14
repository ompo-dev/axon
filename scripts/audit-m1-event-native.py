"""Replay learned state updates in Rust, then compare Qwen on matched samples.

Every context is sent as individual observations, no test labels provided.
The Qwen control receives the complete identical passage before each question.
The state interpreter sees the learned frames, Qwen sees only its pretrained
knowledge and the passage. This is a comparison of task performance, not
matched training or unrestricted conversation.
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
ROOT=Path('.axon-memory/m1-babi-state-20261214');OUT=ROOT/'native'

def main():
    OUT.mkdir(exist_ok=False);model=ROOT/'grammar.json';assert hashlib.sha256(model.read_bytes()).hexdigest()=='b55f189ea80bf75e75a636545dc664e3e0b5f35e1f882e4df885b7df7582ee2e'
    rows=json.loads((ROOT/'records.json').read_text(encoding='utf-8'))
    rng=random.Random(314159);selected={split:set(rng.sample([i for i,r in enumerate(rows) if r['split']==split],16)) for split in ('coref-test','single-test')}
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/event_grammar_probe.exe';start=time.perf_counter()
    p=subprocess.Popen([str(exe),str(model.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1);samples=[];times=[];total=0;counts={}
    try:
        assert p.stdout.readline().strip()=='READY';startup=(time.perf_counter()-start)*1000;cpu=base.cpu_seconds(p.pid)
        def query(s):p.stdin.write(s+'\n');p.stdin.flush();return p.stdout.readline().strip()
        for i,r in enumerate(rows):
            for variant in ('original','renamed'):
                v=r[variant];assert query('/reset')=='RESET';t=time.perf_counter()
                for s in v['passage'].splitlines():assert query('OBS\t'+s)=='OK',(s,i)
                ans=query('ASK\t'+v['question']);ms=(time.perf_counter()-t)*1000;times.append(ms);total+=1
                expected=r['answer'] if variant=='original' else r['renamed_answer'];assert ans=='RESULT\t'+expected,(i,variant,ans,expected)
                key=(r['split'],variant);counts[key]=counts.get(key,0)+int(expected==v['answer'])
                if i in selected[r['split']]:samples.append(dict(split=r['split'],variant=variant,passage=v['passage'],question=v['question'],expected=v['answer'],axon=expected,axon_correct=expected==v['answer'],axon_ms=ms))
        # Stateful interleaving and revision after questions, no reset.
        assert query('/reset')=='RESET'
        m=json.loads(model.read_text(encoding='utf-8'));first=m['explicit'][0];follow=m['implicit'][0]
        make=lambda p,e,v:' '.join(e if x=='@entity' else v if x=='@value' else x for x in p)
        assert query('OBS\t'+make(first,'nex','loca'))=='OK'
        assert query('ASK\t'+make(m['question'],'nex',''))=='RESULT\tloca'
        assert query('OBS\t'+make(first,'zaf','locb'))=='OK'
        assert query('OBS\t'+make(follow,'','locc'))=='OK'
        assert query('ASK\t'+make(m['question'],'nex',''))=='RESULT\tloca'
        assert query('ASK\t'+make(m['question'],'zaf',''))=='RESULT\tlocc'
        assert query('OBS\t'+make(first,'nex','locd'))=='OK'
        assert query('ASK\t'+make(m['question'],'nex',''))=='RESULT\tlocd'
        assert query('/reset')=='RESET';assert query('ASK\t'+make(m['question'],'nex',''))=='UNKNOWN'
        llm.emit(event='native',parity=total,correct=sum(counts.values()),by_split={'/'.join(k):v for k,v in counts.items()},interleaved_revision=True,median_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*len(times))],cpu_seconds=base.cpu_seconds(p.pid)-cpu,startup_ms=startup,model_bytes=model.stat().st_size,**llm.audit.ram(p.pid))
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
    assert p.returncode==0
    with (OUT/'protocol.json').open('x',encoding='utf-8') as f:json.dump(samples,f,ensure_ascii=False,indent=2)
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
                # Raw completion avoids the chat-format failures in earlier
                # experiments; no restricted candidate list or answer key.
                prompt='Read the story and answer with just the current location.\n'+r['passage']+'\nQuestion: '+r['question']+'\nAnswer:'
                t=time.perf_counter();v=llm.request(port,'completion',dict(prompt=prompt,n_predict=24,temperature=0,cache_prompt=True,stop=['\n','<|im_end|>']));r['qwen_ms']=(time.perf_counter()-t)*1000;r['qwen']=v['content'].strip();r['qwen_correct']=r['qwen'].casefold().strip(' .!?')==r['expected'].casefold();llm.emit(event='comparison',**r)
            llm.emit(event='qwen_process',startup_ms=startup,cpu_seconds=base.cpu_seconds(p.pid)-cpu,artifact_bytes=weights.stat().st_size,**llm.audit.ram(p.pid))
        finally:p.terminate();p.wait(timeout=15)
    for split in ('coref-test','single-test','all'):
        for variant in ('original','renamed','all'):
            a=[r for r in samples if (split=='all' or r['split']==split) and (variant=='all' or r['variant']==variant)]
            llm.emit(event='summary',split=split,variant=variant,n=len(a),axon=sum(r['axon_correct'] for r in a),qwen=sum(r['qwen_correct'] for r in a),axon_median_ms=statistics.median(r['axon_ms'] for r in a),qwen_median_ms=statistics.median(r['qwen_ms'] for r in a))
    with (OUT/'records.json').open('x',encoding='utf-8') as f:json.dump(samples,f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
