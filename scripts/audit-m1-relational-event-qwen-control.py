"""Stronger Qwen control: two training demonstrations and valid output grammar.

The answer universe is supplied from training only. This removes output
format errors, but is not an unrestricted natural-language comparison.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import statistics
import subprocess
import time

def module(name,file):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=module('audit','audit-m1-relational-event-native.py');g=module('learn','audit-m1-relational-events.py').g
llm=a.llm;ROOT=a.ROOT;OUT=ROOT/'relations-v2/constrained'

def main():
    OUT.mkdir(exist_ok=False)
    rows=json.loads((a.OUT/'protocol.json').read_text(encoding='utf-8'))
    examples={};grammar={}
    for k in ('object','chain','count','list'):
        fit=g.load(k+'-train');ordered=sorted(fit,key=lambda r:len(r['passage']));first=ordered[0];second=next(r for r in ordered if r['answer']!=first['answer'])
        examples[k]=[first,second]
        values=sorted(set(r['answer'] for r in fit))
        grammar[k]='root ::= '+' | '.join(json.dumps(s) for s in values)
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    exe=next((llm.ROOT/'llama').rglob('llama-server.exe'));weights=llm.ROOT/'Qwen3-0.6B-Q8_0.gguf'
    with weights.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
    with (OUT/'server.log').open('x',encoding='utf-8') as log:
        start=time.perf_counter();p=subprocess.Popen([str(exe.resolve()),'-m',str(weights.resolve()),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','4','-tb','4','-c','8192','-np','1'],stdout=log,stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('server exited')
                try:
                    if llm.request(port,'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.25)
            else:raise RuntimeError('health timeout')
            startup=(time.perf_counter()-start)*1000;cpu=a.base.cpu_seconds(p.pid)
            def example(r):return r['passage']+'\nQuestion: '+r['question']+'\nAnswer: '+r['answer']+'\n\n'
            for r in rows:
                k=r['kind'];prompt='Answer the final question from its story.\n\n'+''.join(example(e) for e in examples[k])+r['passage']+'\nQuestion: '+r['question']+'\nAnswer:'
                t=time.perf_counter();v=llm.request(port,'completion',dict(prompt=prompt,n_predict=32,temperature=0,cache_prompt=True,grammar=grammar[k],stop=['\n','<|im_end|>']));r['qwen_ms']=(time.perf_counter()-t)*1000;r['qwen']=v['content'].strip();r['qwen_correct']=a.correct(k,r['qwen'],r['expected']);llm.emit(event='comparison',**{k:v for k,v in r.items() if k!='passage'})
            llm.emit(event='process',startup_ms=startup,cpu_seconds=a.base.cpu_seconds(p.pid)-cpu,**llm.audit.ram(p.pid))
        finally:p.terminate();p.wait(timeout=15)
    for k in ('object','chain','count','list','all'):
        v=[r for r in rows if k=='all' or r['kind']==k];llm.emit(event='summary',kind=k,n=len(v),axon=sum(r['axon_correct'] for r in v),qwen=sum(r['qwen_correct'] for r in v),axon_median_ms=statistics.median(r['axon_ms'] for r in v),qwen_median_ms=statistics.median(r['qwen_ms'] for r in v))
    (OUT/'records.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
