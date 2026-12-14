"""Diagnostic execution of the same learned SCAN program by AXON and Qwen.

Qwen is supplied a textual rendering of the entire frozen learned grammar;
this compares execution, not training or general linguistic competence.
"""
import importlib.util
import json
from pathlib import Path
import random
import socket
import statistics
import subprocess
import time

def load_module(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

llm=load_module('llm_control','audit-m1-local-llm.py');lang=load_module('scan','audit-m1-compositional-language.py')

def main():
    model=json.loads((lang.ROOT/'opposite_right-model-analogical.json').read_text());rules=[];symbols=set()
    for k,v in model['atoms'].items():rules.append(f'"{k}" -> '+ ' '.join(v));symbols.update(v)
    for side,k,v in model['unary']:
        rules.append((f'X"{k}"' if side=='suffix' else f'"{k}"X')+' -> '+ ' '.join('X' if x is None else x for x in v));symbols.update(x for x in v if x is not None)
    for k,v in model['binary'].items():rules.append(f'X"{k}"Y -> '+ ('X Y' if v=='forward' else 'Y X'))
    m=lang.Learner.__new__(lang.Learner);m.atoms={k:tuple(v) for k,v in model['atoms'].items()};m.unary={(s,k):tuple(v) for s,k,v in model['unary']};m.binary=model['binary'];m.scoped=model['scoped']
    rows=lang.load('template_split/tasks_test_template_opposite_right.txt');selected=random.Random(20261214).sample([(k,v) for k,v in rows.items() if len(v)<=16],16)
    grammar='root ::= action (" " action)*\naction ::= '+' | '.join(json.dumps(s) for s in sorted(symbols));header='Interpret commands using exactly the following learned rules. X and Y are recursively expanded action sequences. Resolve the binary connectors first. Output only the resulting action sequence, with spaces.\n'+'\n'.join(rules)
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    exe=next((llm.ROOT/'llama').rglob('llama-server.exe'));weights=llm.ROOT/'Qwen3-0.6B-Q8_0.gguf'
    results=[]
    with (llm.ROOT/'server-scan.log').open('x',encoding='utf-8') as log:
        p=subprocess.Popen([str(exe.resolve()),'-m',str(weights.resolve()),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','4','-tb','4','-c','4096','-np','1'],stdout=log,stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('server exited')
                try:
                    if llm.request(port,'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.25)
            else:raise RuntimeError('server health timeout')
            for q,y in selected:
                expected=' '.join(y);t=time.perf_counter();a=m.parse(q);ms=(time.perf_counter()-t)*1000;assert a==y;prompt='<|im_start|>system\n'+header+'<|im_end|>\n<|im_start|>user\nCommand: '+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n';t=time.perf_counter();v=llm.request(port,'completion',dict(prompt=prompt,n_predict=128,temperature=0,cache_prompt=True,grammar=grammar,stop=['<|im_end|>']));elapsed=(time.perf_counter()-t)*1000;answer=v['content'].strip();row=dict(event='test',command=q,expected=expected,qwen=answer,qwen_correct=answer==expected,axon_correct=True,axon_python_ms=ms,qwen_ms=elapsed,timings=v.get('timings',{}));results.append(row);llm.emit(**row)
            llm.emit(event='summary',n=len(results),qwen_correct=sum(r['qwen_correct'] for r in results),axon_correct=len(results),qwen_median_ms=statistics.median(r['qwen_ms'] for r in results),axon_python_median_ms=statistics.median(r['axon_python_ms'] for r in results),**llm.audit.ram(p.pid))
        finally:p.terminate();p.wait(timeout=15)

if __name__=='__main__':main()
