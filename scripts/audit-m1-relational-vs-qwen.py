"""Compare frozen directional candidate graph with Qwen on 14 dialogues.

The teacher gets the same relation calibration examples; both receive the
same source words. AXON receives an explicit structured relation slot on
turn one, then a bare subject. No unrestricted language parsing is claimed.
The AXON artifact was precomputed transductively for the source universe.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import socket
import statistics
import struct
import subprocess
import sys
import time

def module(name,path):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(path));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
llm=module('control','audit-m1-local-llm.py')
base=module('benchmark','audit-m1-digested-vs-qwen.py')
ROOT=Path('.axon-memory/m1-relational-digestion-20261214')
RAW='--completion' in sys.argv
EXTENDED='--extended' in sys.argv
OUT=ROOT/('matched-extended' if EXTENDED else 'matched-completion' if RAW else 'matched')
VOCAB=Path('.axon-memory/m1-expanded-digestion-20261214/expanded.axdg')

def calibration():
    # Reconstruct the exact deterministic source-disjoint split.
    b=VOCAB.read_bytes();assert hashlib.sha256(b).hexdigest()=='46a2c551b1f9b4a3b0f61e8e780d0ceb1959adf115fbe1bf85589aeb41aca9a2'
    n=struct.unpack_from('<H',b,40)[0];pos=42;words=[]
    for _ in range(n):
        k=b[pos];pos+=1;words.append(b[pos:pos+k].decode());pos+=k+24
    assert pos==len(b) and words==sorted(words);ids={w:i for i,w in enumerate(words)}
    data=(ROOT/'questions-words.txt').read_bytes();assert hashlib.sha256(data).hexdigest()=='8c29b3332afc46f3fb8be04cb5297bf96f39aa7131272dff57869b4485b22a36'
    groups={}
    for line in data.decode().splitlines():
        if line.startswith(':'):name=line[1:].strip();groups[name]=set()
        else:
            a,b,c,d=line.casefold().split();groups[name].update(((a,b),(c,d)))
    fit={};test={}
    for name,pairs in groups.items():
        p={}
        for x,y in sorted(pairs):
            if x in ids and y in ids:p.setdefault(ids[x],set()).add(ids[y])
        sources=sorted(p);random.Random(20261214).shuffle(sources)
        if len(sources)<12:continue
        cut=min(12,max(4,len(sources)//3));nval=max(3,len(sources)//5)
        fit[name]=[(words[i],words[j]) for i in sources[:cut] for j in sorted(p[i])]
        test[name]={words[i] for i in sources[cut+nval:]}
    return fit,test

def main():
    OUT.mkdir(exist_ok=False);fit,test=calibration();folder=ROOT/('extended' if EXTENDED else 'controlled');model=folder/'relations.json'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==('530f4c52edae140228418a89f25729963d0a6433d6c4f11a02a72df1f46c799d' if EXTENDED else 'f82d3cf3b8944667b5565f11fb9c2c2568ce656f6347173dfcb7bb134d111692')
    records=json.loads((folder/'records.json').read_text(encoding='utf-8'))
    groups={}
    for r in records:
        assert r['source'] in test[r['relation']]
        groups.setdefault(r['relation'],[]).append(r)
    # Fixed sample: at most six distinct source queries per family, without
    # filtering by prediction correctness. Each family is one dialogue.
    rng=random.Random(20261214);samples={k:rng.sample(v,min(6,len(v))) for k,v in groups.items()}
    (OUT/'protocol.json').write_text(json.dumps(dict(calibration=fit,queries={k:[r['source'] for r in v] for k,v in samples.items()}),ensure_ascii=False,indent=2),encoding='utf-8')
    rows=[];def_emit=llm.emit
    def emit(**v):rows.append(v);def_emit(**v)
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/relational_digestion_probe.exe';start=time.perf_counter()
    p=subprocess.Popen([str(exe),str(model.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
    try:
        assert p.stdout.readline().strip()=='READY';startup=(time.perf_counter()-start)*1000;cpu=base.cpu_seconds(p.pid)
        def query(s):
            p.stdin.write(s+'\n');p.stdin.flush();return p.stdout.readline().strip()
        # Exhaustive native parity over all 211 extracted edges.
        for r in records:assert query(r['relation']+'\t'+r['source'])=='CANDIDATES\t'+' '.join(r['predicted'])
        assert query('/reset')=='RESET';assert query('\t'+records[0]['source'])=='UNKNOWN'
        for relation,group in samples.items():
            assert query('/reset')=='RESET'
            for turn,r in enumerate(group):
                t=time.perf_counter();v=query((relation if turn==0 else '')+'\t'+r['source']);ms=(time.perf_counter()-t)*1000
                assert v.startswith('CANDIDATES\t');answer=v.split('\t')[1].split()[0]
                emit(event='test',method='axon',relation=relation,turn=turn+1,source=r['source'],expected=r['expected'],answer=answer,correct=answer in r['expected'],ms=ms)
        emit(event='process',method='axon',startup_ms=startup,cpu_seconds=base.cpu_seconds(p.pid)-cpu,parity=len(records),artifact_bytes=model.stat().st_size,**llm.audit.ram(p.pid))
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
    assert p.returncode==0
    if EXTENDED:
        # Reuse the strongest already-measured Qwen control, preserving its
        # exact answers and timings rather than selecting another run.
        previous=json.loads((ROOT/'matched-completion/records.json').read_text(encoding='utf-8'))
        qwen=[r for r in previous if r.get('method')=='qwen' and r['event']=='test']
        native=[r for r in rows if r.get('method')=='axon' and r['event']=='test']
        assert [(r['relation'],r['source'],r['expected'],r['turn']) for r in native]==[(r['relation'],r['source'],r['expected'],r['turn']) for r in qwen]
        for r in previous:
            if r.get('method')=='qwen' and r['event'] in ('test','process'):emit(**{**r,'reused_control':True})
        summarize(rows,samples,emit)
        (OUT/'records.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');return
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
            for relation,group in samples.items():
                prompt='<|im_start|>system\nApply the same relation as the examples. For each new word, output only the corresponding English word. Keep applying that relation on following turns.\nRelation: '+relation+'\nExamples:\n'+'\n'.join(x+' -> '+y for x,y in fit[relation])+'<|im_end|>\n'
                for turn,r in enumerate(group):
                    prompt+=f'<|im_start|>user\n{r["source"]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                    current=('Complete the analogy pairs.\n'+'\n'.join(x+' -> '+y for x,y in fit[relation])+'\n'+r['source']+' ->') if RAW else prompt
                    t=time.perf_counter();v=llm.request(port,'completion',dict(prompt=current,n_predict=16,temperature=0,cache_prompt=True,stop=['\n','<|im_end|>'] if RAW else ['<|im_end|>']));ms=(time.perf_counter()-t)*1000;answer=v['content'].strip();norm=answer.casefold().strip(' .!?"\'')
                    emit(event='test',method='qwen',relation=relation,turn=turn+1,source=r['source'],expected=r['expected'],answer=answer,correct=norm in r['expected'],ms=ms)
                    prompt+=answer+'<|im_end|>\n'
            emit(event='process',method='qwen',startup_ms=startup,cpu_seconds=base.cpu_seconds(p.pid)-cpu,artifact_bytes=weights.stat().st_size,**llm.audit.ram(p.pid))
        finally:p.terminate();p.wait(timeout=15)
    summarize(rows,samples,emit)
    (OUT/'records.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')

def summarize(rows,samples,emit):
    for method in ('axon','qwen'):
        a=[r for r in rows if r['event']=='test' and r['method']==method];follow=[r for r in a if r['turn']>1]
        emit(event='summary',method=method,n=len(a),correct=sum(r['correct'] for r in a),follow_n=len(follow),follow_correct=sum(r['correct'] for r in follow),median_ms=statistics.median(r['ms'] for r in a),perfect_dialogues=sum(all(r['correct'] for r in a if r['relation']==k) for k in samples))

if __name__=='__main__':main()
