"""Quantize the learned memory encoder and test the actual interactive process."""
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('assoc',Path(__file__).with_name('audit-m1-associative-language.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
from axon_associative_runtime import Memory,encode,lexical
torch=a.torch;ROOT=a.OUT

def main():
    torch.set_num_threads(1);model=a.Encoder();model.load_state_dict(torch.load(ROOT/'encoder.pt',map_location='cpu',weights_only=True));model.eval()
    with np.load(ROOT/'calibration.npz',allow_pickle=False) as c:idf=c['idf'];mix=c['mix'];threshold=c['threshold']
    emb=model.emb.weight.detach().numpy();scale=np.maximum(np.max(abs(emb),axis=1)/127,1e-9).astype(np.float32);quant=np.round(emb/scale[:,None]).clip(-127,127).astype(np.int8)
    path=ROOT/'compact.npz'
    with path.open('xb') as f:np.savez(f,emb=quant,scale=scale,out=model.out.weight.detach().numpy(),idf=idf,mix=mix,threshold=threshold)
    test=a.load('test');memory=Memory(path,ROOT/'bank.json');x,y=a.prepare(test,idf);lex=(lexical(y)@lexical(x).T).toarray();base=(1-mix)*lex+mix*(a.neural(model,y)@a.neural(model,x).T);comp=(1-mix)*lex+mix*(memory.embed(y)@memory.embed(x).T)
    print(json.dumps(dict(event='quantization',float_bytes=(ROOT/'encoder.pt').stat().st_size+(ROOT/'calibration.npz').stat().st_size,compact_bytes=path.stat().st_size,score_delta=float(abs(comp-base).max()),same_top1=int((base.argmax(1)==comp.argmax(1)).sum()),float_rank=a.ranks(base),compact_rank=a.ranks(comp))),flush=True)
    times=[];ok=accepted=0
    for row in test:
        t=time.perf_counter();r=memory.ask(row['question_pt_paraphase']);times.append(time.perf_counter()-t);accepted+=r['status']=='recalled';ok+=r.get('source')==row['id_qa']
    print(json.dumps(dict(event='runtime',n=len(test),accepted=accepted,correct=ok,median_ms=statistics.median(times)*1000,p95_ms=float(np.percentile(times,95))*1000)),flush=True)
    def run(bank,queries):
        p=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('axon-chat-lab.py')),'--model',str(path),'--bank',str(bank),'--jsonl'],input='\n'.join(queries)+'\n',encoding='utf-8',capture_output=True,check=True,env={**os.environ,'PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'1'});return [json.loads(v) for v in p.stdout.splitlines()]
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'memory.json';question='Qual é o código atual da estação Aurora?';answer='O código da estação Aurora é 7249.';record={'source':'sensor-aurora','question':question,'answer':answer}
        r=run(p,['/remember '+json.dumps(record,ensure_ascii=False),'Qual o código da estação Aurora?']);assert r[0]['status']=='remembered' and r[1]['answer']==answer
        record['answer']='O código da estação Aurora é 1983.';r=run(p,[question,'/remember '+json.dumps(record,ensure_ascii=False),question]);assert r[0]['answer']==answer and r[2]['answer']==record['answer']
        r=run(p,[question,'/forget sensor-aurora',question]);assert r[0]['answer']==record['answer'] and r[2]['status']=='abstain'
        assert run(p,[question])[0]['status']=='abstain'
        print(json.dumps(dict(event='interactive_process',restart_revision_retraction=True,source=record['source'])),flush=True)

if __name__=='__main__':main()
