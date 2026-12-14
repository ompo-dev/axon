"""Matched memory retrieval and separate open-language diagnostic on Windows.

Qwen has pretrained knowledge; AXON's experimental generator has only its
small Portuguese training corpus. This is not a matched training comparison.
"""
import csv
from collections import Counter
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import statistics
import struct
import subprocess
import sys
import time
import urllib.request as http

ROOT=Path('.axon-memory/m1-llm-control-20261214');DATA=Path('.axon-memory/m1-grounded-language-20261211')
spec=importlib.util.spec_from_file_location('native_audit',Path(__file__).with_name('audit-m1-sensory-native-process.py'));audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
def emit(**v):print(json.dumps(v,ensure_ascii=True),flush=True)
def request(port,path,body=None):
    req=http.Request(f'http://127.0.0.1:{port}/{path}',data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with http.urlopen(req,timeout=120) as r:return json.load(r)
def clean(s):return ' '.join(s.split())
def lexical_control(rows):
    # Lightweight non-neural retrieval baseline. IDF uses only the offered bank.
    def features(s):
        s=' '+clean(s.casefold())+' ';return Counter(s[j:j+3] for j in range(len(s)-2))
    docs=[features(r['question_pt_origin']) for r in rows];df=Counter(k for d in docs for k in d);idf=lambda k:1+math.log((1+len(docs))/(1+df[k]))
    def vector(c):
        v={k:n*idf(k) for k,n in c.items()};norm=math.sqrt(sum(x*x for x in v.values())) or 1;return {k:x/norm for k,x in v.items()}
    bank=[vector(d) for d in docs];correct=0;times=[]
    for j,r in enumerate(rows):
        start=time.perf_counter();q=vector(features(r['question_pt_paraphase']));k=max(range(len(bank)),key=lambda k:sum(v*bank[k].get(t,0) for t,v in q.items()));times.append((time.perf_counter()-start)*1000);correct+=int(k==j)
    emit(event='lexical_control',method='char-trigram-tfidf',n=len(rows),correct=correct,median_ms=statistics.median(times))
def main():
    constrained='--grammar' in sys.argv;cached='--cached' in sys.argv or constrained
    with (DATA/'pira-test.csv').open(encoding='utf-8-sig',newline='') as f:all_rows=[r for r in csv.DictReader(f) if all(r[k].strip() for k in ('question_pt_origin','question_pt_paraphase','answer_pt_origin'))]
    rows=random.Random(20261214).sample(all_rows,24);bank=ROOT/'matched-bank.bin';header=(DATA/'sensory-packed-bank.bin').read_bytes()[:32]
    if '--lexical' in sys.argv:lexical_control(rows);return
    payload=bytearray(header+struct.pack('<I',len(rows)))
    for r in rows:
        for k in ('question_pt_origin','answer_pt_origin'):
            b=r[k].encode();payload.extend(struct.pack('<I',len(b))+b)
    if bank.exists():assert bank.read_bytes()==payload
    else:
        with bank.open('xb') as f:f.write(payload)
    # Both systems have the same 24 original questions, linked to the same
    # answers. LLM chooses an ID, host resolves it to the corresponding answer.
    # The paraphrases are held out from the bank, but previously used for AXON diagnostics.
    context='\n'.join(f'{i+1}: {clean(r["question_pt_origin"])}' for i,r in enumerate(rows))
    prompts=[clean(r['question_pt_paraphase']) for r in rows];native=[]
    start=time.perf_counter();p=subprocess.Popen([str((DATA/'sensory-memory-probe.exe').resolve()),'--serve',str(bank.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
    try:
        assert p.stdout.readline().strip()=='READY';startup=(time.perf_counter()-start)*1000
        for j,q in enumerate(prompts):
            t=time.perf_counter();p.stdin.write(q+'\n');p.stdin.flush();answer=p.stdout.readline().rstrip('\n');ms=(time.perf_counter()-t)*1000
            idx=None if answer=='ABSTAIN' else int(answer.split('\t',3)[1])+1;row=dict(event='retrieval',method='axon-native',id=j+1,chosen=idx,correct=idx==j+1,ms=ms);native.append(row);emit(**row)
        emit(event='process',method='axon-native',startup_ms=startup,bank_bytes=bank.stat().st_size,exe_bytes=(DATA/'sensory-memory-probe.exe').stat().st_size,**audit.ram(p.pid))
    finally:
        p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    exe=next((ROOT/'llama').rglob('llama-server.exe'));model=ROOT/'Qwen3-0.6B-Q8_0.gguf';env={**os.environ,'PYTHONIOENCODING':'utf-8'}
    with (ROOT/('server-grammar.log' if constrained else 'server-cached.log' if cached else 'server.log')).open('x',encoding='utf-8') as log:
        start=time.perf_counter();p=subprocess.Popen([str(exe.resolve()),'-m',str(model.resolve()),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','4','-tb','4','-c','4096','-np','1'],stdout=log,stderr=log,env=env)
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('llama server exited; inspect server.log')
                try:
                    if request(port,'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.25)
            else:raise RuntimeError('server health timeout')
            startup=(time.perf_counter()-start)*1000;emit(event='process',method='qwen',startup_ms=startup,weight_bytes=model.stat().st_size,**audit.ram(p.pid))
            def answer(q,limit):
                prompt='<|im_start|>system\nResponda em portugues. Siga o formato solicitado.<|im_end|>\n<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                opts=dict(prompt=prompt,n_predict=limit,temperature=0,cache_prompt=cached,stop=['<|im_end|>'])
                if constrained:opts['grammar']='root ::= '+ ' | '.join('"'+str(j)+'"' for j in range(1,25))
                t=time.perf_counter();v=request(port,'completion',opts);return v['content'].strip(),(time.perf_counter()-t)*1000,v.get('timings',{})
            llm=[]
            for j,q in enumerate(prompts):
                instruction=('Escolha a pergunta mais semelhante a consulta. Uma das 24 e correta. Responda apenas o numero de 1 a 24.' if cached else 'Escolha o numero da pergunta que tem o mesmo significado da consulta. Responda somente o numero inteiro. Se nenhuma, responda 0.')
                result,ms,timing=answer(instruction+'\n'+context+'\nConsulta: '+q,8)
                match=re.fullmatch(r'\s*(\d+)\s*[.]?\s*',result);idx=int(match[1]) if match else None;row=dict(event='retrieval',method='qwen',id=j+1,chosen=idx,correct=idx==j+1,ms=ms,raw=result,timings=timing);llm.append(row);emit(**row)
            emit(event='process_after',method='qwen',**audit.ram(p.pid))
            # Open-ended language diagnostic: exact short answer constraints.
            questions=[('Qual e a capital do Brasil? Responda apenas o nome.','brasília'),('Quanto e 17 mais 26? Responda apenas o numero.','43'),('Qual planeta e conhecido como planeta vermelho? Responda apenas o nome.','marte'),('Qual e o maior oceano da Terra? Responda apenas o nome.','pacífico'),('Qual e a formula quimica da agua?','h2o'),('Se todos os gatos sao mamiferos e Mimi e um gato, Mimi e um mamifero? Responda sim ou nao.','sim'),('Qual o antônimo de quente? Responda apenas uma palavra.','frio'),('Qual e o dobro de 19? Responda apenas o numero.','38')]
            def norm(s):return re.sub(r'[^\w]','',s.casefold())
            for q,a in ([] if cached else questions):
                result,ms,timing=answer(q,24);emit(event='open',method='qwen',question=q,expected=a,answer=result,correct=norm(result)==norm(a),ms=ms,timings=timing)
            for name,rs in [('axon-native',native),('qwen',llm)]:emit(event='summary',method=name,n=len(rs),correct=sum(r['correct'] for r in rs),median_ms=statistics.median(r['ms'] for r in rs),p95_ms=sorted(r['ms'] for r in rs)[int(.95*len(rs))])
        finally:
            p.terminate();p.wait(timeout=15)
    if cached:return
    # Legacy AXON generation is isolated from the new non-token cognitive core.
    gen=subprocess.Popen([sys.executable,'-B','scripts/axon-chat-lab.py','--bank',str(ROOT/'empty-chat-bank.json'),'--experimental-generate','--jsonl'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',env=env,bufsize=1)
    try:
        for q,a in questions:
            t=time.perf_counter();gen.stdin.write(q+'\n');gen.stdin.flush();v=json.loads(gen.stdout.readline());ms=(time.perf_counter()-t)*1000;result=v.get('answer','');emit(event='open',method='axon-legacy-generator',question=q,expected=a,answer=result,correct=norm(result)==norm(a),ms=ms)
        emit(event='process_after',method='axon-legacy-generator',**audit.ram(gen.pid))
    finally:
        if gen.poll() is None:gen.stdin.write('/exit\n');gen.stdin.flush();gen.wait(timeout=15)

if __name__=='__main__':main()
