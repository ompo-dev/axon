"""Prospective comparison of the digested graph with the original Qwen.

Open questions and dialogue reach the unmodified AXDG probe as raw text.
Only the forced-choice association task has a generic graph-score adapter.
No facts, answers or conversation history are injected into the AXON graph.
Teacher is launched only after AXON exits.
"""
import ctypes as c
import ctypes.wintypes as wt
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import socket
import statistics
import subprocess
import time
import unicodedata

spec=importlib.util.spec_from_file_location('control',Path(__file__).with_name('audit-m1-local-llm.py'))
llm=importlib.util.module_from_spec(spec);spec.loader.exec_module(llm)
ROOT=Path('.axon-memory/m1-weight-digestion-20261214')
OUT=ROOT/'comparison-20261214'

# English lexical anchors match the imported vocabulary. Labels fixed
# before scoring, not selected from extracted neighbors.
PAIRS=[('water','river','keyboard'),('doctor','hospital','guitar'),
       ('bird','wing','carpet'),('bread','food','planet'),
       ('music','guitar','mountain'),('winter','snow','pencil'),
       ('teacher','school','ocean'),('car','road','flower'),
       ('dog','animal','computer'),('moon','night','bread'),
       ('book','reading','engine'),('fish','sea','chair')]
FACTS=[('Qual é a capital da Argentina?','buenos aires'),
       ('Qual é o símbolo químico do ouro?','au'),
       ('Quantos lados tem um hexágono?','6'),
       ('Quanto é 23 vezes 4?','92'),
       ('Qual órgão bombeia o sangue pelo corpo humano?','coração'),
       ('Qual é a língua oficial do Brasil?','português'),
       ('Qual é o maior planeta do Sistema Solar?','júpiter'),
       ('Se todo A é B e todo B é C, todo A é C?','sim')]
DIALOGUES=[
    [('Meu nome fictício é Lia e meu animal é um coelho chamado Nino. Qual é meu nome?','lia'),
     ('Qual é o nome do meu animal?','nino'),
     ('Agora o nome dele mudou para Bento. Qual é o novo nome?','bento'),
     ('Qual é o nome atual do animal e qual é o meu?','bento|lia')],
    [('Tenho 12 caixas com 3 livros em cada. Quantos livros tenho?','36'),
     ('Vendi 8 deles. Quantos sobraram?','28'),
     ('Comprei mais 5 livros. Quantos tenho agora?','33'),
     ('Quantos livros vendi inicialmente?','8')],
    [('Marta tem uma bicicleta azul. Pedro tem uma bicicleta verde. Qual é a cor da bicicleta de Marta?','azul'),
     ('E a de Pedro?','verde'),
     ('Eles trocaram de bicicletas. Qual é a cor da bicicleta de Marta agora?','verde'),
     ('E de Pedro, depois da troca?','azul')]]
OPEN=[('Explique em duas frases por que o gelo derrete ao receber calor.','explicação física: energia térmica e mudança de estado'),
      ('Escreva um conselho prático para organizar uma semana de estudos.','conselho coerente, acionável e em português')]

def norm(s):
    s=unicodedata.normalize('NFKD',s.casefold())
    return ' '.join(re.findall(r'[a-z0-9]+',''.join(x for x in s if not unicodedata.combining(x))))

def exact(answer,expected):
    a=norm(answer);e=expected.split('|')
    return a==norm(e[0]) if len(e)==1 else all(re.search(r'\b'+re.escape(norm(v))+r'\b',a) for v in e)

def cpu_seconds(pid):
    op=c.windll.kernel32.OpenProcess;op.argtypes=[wt.DWORD,wt.BOOL,wt.DWORD];op.restype=wt.HANDLE
    close=c.windll.kernel32.CloseHandle;close.argtypes=[wt.HANDLE]
    f=c.windll.kernel32.GetProcessTimes;f.argtypes=[wt.HANDLE]+[c.POINTER(wt.FILETIME)]*4
    h=op(0x1000,False,pid)
    if not h:raise OSError('OpenProcess')
    try:
        a,b,k,u=[wt.FILETIME() for _ in range(4)]
        if not f(h,c.byref(a),c.byref(b),c.byref(k),c.byref(u)):raise OSError('GetProcessTimes')
        return sum((v.dwHighDateTime<<32)+v.dwLowDateTime for v in (k,u))/1e7
    finally:close(h)

def main():
    OUT.mkdir(exist_ok=False);rows=[]
    def receipt(**r):rows.append(r);llm.emit(**r)
    graph=ROOT/'relations.axdg';assert hashlib.sha256(graph.read_bytes()).hexdigest()=='3eb6e4f97fb31a744821688d2cfef9d403367ff1e8e9a2301245195c63946862'
    # Alternate the position of the correct answer deterministically.
    questions=[dict(anchor=a,options=[b,d] if i%2==0 else [d,b],expected='A' if i%2==0 else 'B') for i,(a,b,d) in enumerate(PAIRS)]
    (OUT/'protocol.json').write_text(json.dumps(dict(semantic=questions,facts=FACTS,dialogues=DIALOGUES,open=OPEN),ensure_ascii=False,indent=2),encoding='utf-8')
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/digested_knowledge_probe.exe'
    start=time.perf_counter();p=subprocess.Popen([str(exe),str(graph.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
    try:
        assert p.stdout.readline().strip()=='READY\t8192\t250529';startup=(time.perf_counter()-start)*1000;cpu=cpu_seconds(p.pid)
        def query(s):
            p.stdin.write(s+'\n');p.stdin.flush();return p.stdout.readline().strip()
        for i,q in enumerate(questions):
            t=time.perf_counter();values=[query(q['anchor']+'\t'+v) for v in q['options']];scores=[float(v.split('\t')[1]) if v.startswith('SCORE\t') else None for v in values];ms=(time.perf_counter()-t)*1000
            ans=('A' if scores[0]>scores[1] else 'B') if None not in scores and scores[0]!=scores[1] else 'UNKNOWN'
            receipt(event='test',method='axon',category='association',id=i,question=q,answer=ans,scores=scores,correct=ans==q['expected'],ms=ms)
        for category,group in [('fact',FACTS),('open',OPEN)]:
            for i,(q,e) in enumerate(group):
                t=time.perf_counter();v=query(q);receipt(event='test',method='axon',category=category,id=i,question=q,expected=e,answer=v,correct=exact(v,e) if category=='fact' else None,ms=(time.perf_counter()-t)*1000)
        for j,dialogue in enumerate(DIALOGUES):
            for i,(q,e) in enumerate(dialogue):
                t=time.perf_counter();v=query(q);receipt(event='test',method='axon',category='dialogue',id=j*4+i,dialogue=j,turn=i+1,question=q,expected=e,answer=v,correct=exact(v,e),ms=(time.perf_counter()-t)*1000)
        receipt(event='process',method='axon',startup_ms=startup,cpu_seconds=cpu_seconds(p.pid)-cpu,artifact_bytes=graph.stat().st_size,exe_bytes=exe.stat().st_size,**llm.audit.ram(p.pid))
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
    assert p.returncode==0
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    exe=next((llm.ROOT/'llama').rglob('llama-server.exe'));weights=llm.ROOT/'Qwen3-0.6B-Q8_0.gguf'
    with (weights.open('rb')) as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
    with (OUT/'server.log').open('x',encoding='utf-8') as log:
        start=time.perf_counter();p=subprocess.Popen([str(exe.resolve()),'-m',str(weights.resolve()),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','4','-tb','4','-c','4096','-np','1'],stdout=log,stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('server exited')
                try:
                    if llm.request(port,'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.25)
            else:raise RuntimeError('server health timeout')
            startup=(time.perf_counter()-start)*1000;cpu=cpu_seconds(p.pid)
            def answer(q,history=(),limit=32,grammar=None):
                # Explicit Qwen3 chat format, non-thinking mode. Real assistant
                # outputs, including errors, are kept in the conversation.
                prompt='<|im_start|>system\nResponda de forma direta e correta em português. Quando pedirem resposta curta, dê apenas a resposta.<|im_end|>\n'
                for user,assistant in history:prompt+=f'<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant}<|im_end|>\n'
                prompt+=f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                opts=dict(prompt=prompt,n_predict=limit,temperature=0,cache_prompt=True,stop=['<|im_end|>'])
                if grammar:opts['grammar']=grammar
                t=time.perf_counter();v=llm.request(port,'completion',opts);return v['content'].strip(),(time.perf_counter()-t)*1000,v.get('timings',{})
            for i,q in enumerate(questions):
                a,b=q['options'];prompt=f'Qual palavra tem associação semântica mais forte com "{q["anchor"]}"? A: {a}. B: {b}. Responda A ou B.'
                v,ms,t=answer(prompt,limit=4,grammar='root ::= "A" | "B"')
                receipt(event='test',method='qwen',category='association',id=i,question=q,answer=v,correct=v==q['expected'],ms=ms,timings=t)
            for category,group in [('fact',FACTS),('open',OPEN)]:
                for i,(q,e) in enumerate(group):
                    v,ms,t=answer(q+(' Responda apenas a resposta curta.' if category=='fact' else ''),limit=24 if category=='fact' else 96)
                    receipt(event='test',method='qwen',category=category,id=i,question=q,expected=e,answer=v,correct=exact(v,e) if category=='fact' else None,ms=ms,timings=t)
            for j,dialogue in enumerate(DIALOGUES):
                history=[]
                for i,(q,e) in enumerate(dialogue):
                    v,ms,t=answer(q,history,limit=32);history.append((q,v))
                    receipt(event='test',method='qwen',category='dialogue',id=j*4+i,dialogue=j,turn=i+1,question=q,expected=e,answer=v,correct=exact(v,e),ms=ms,timings=t)
            receipt(event='process',method='qwen',startup_ms=startup,cpu_seconds=cpu_seconds(p.pid)-cpu,artifact_bytes=weights.stat().st_size,exe_bytes=exe.stat().st_size,**llm.audit.ram(p.pid))
        finally:p.terminate();p.wait(timeout=15)
    for method in ('axon','qwen'):
        for cat in ('association','fact','dialogue','open'):
            a=[r for r in rows if r.get('method')==method and r.get('category')==cat];times=sorted(r['ms'] for r in a)
            receipt(event='summary',method=method,category=cat,n=len(a),strict_correct=sum(r['correct'] is True for r in a),unscored=sum(r['correct'] is None for r in a),median_ms=statistics.median(times),max_ms=max(times),unknown=sum(r['answer']=='UNKNOWN' for r in a))
    (OUT/'records.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
