"""Matched small diagnostic: same passages, current and two prior questions.

No gold answers in either inference path. The 32 questions are selected by
hash, never by the model's score. This subset was already consumed by the
native campaign, and does not establish new independent generalization.
"""
import hashlib,importlib.util,json,socket,statistics,subprocess,time
from pathlib import Path

def load(name,file):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=load('reader','audit-m1-coqa-reader.py');llm=load('llm','audit-m1-local-llm.py')
ROOT=a.ROOT

def main():
    out=ROOT/'qwen-matched-v2.json';assert not out.exists()
    dev=a.unique(a.load('validation'));rows=list(a.questions(dev[96:]));rows=sorted(rows,key=lambda r:hashlib.sha256((r['story']+':'+str(r['turn'])).encode()).digest())[:32]
    control=json.loads((ROOT/'contextual-v2-campaign.json').read_bytes());lookup={(r['mode'],r['story'],r['turn']):r for r in control['records']}
    result=[]
    for mode in ('v1','v2'):
        for r in rows:
            v=lookup[mode,r['story'],r['turn']];result.append(dict(mode=mode,story=r['story'],turn=r['turn'],answer=v['answer'],expected=v['expected'],em=v['em'],f1=v['f1'],ms=v['us']/1000))
    weights=llm.ROOT/'Qwen3-0.6B-Q8_0.gguf';assert hashlib.sha256(weights.read_bytes()).hexdigest()=='9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
    exe=next((llm.ROOT/'llama').rglob('llama-server.exe'))
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    with (ROOT/'qwen-control-v2.log').open('x',encoding='utf8') as log:
        p=subprocess.Popen([str(exe.resolve()),'-m',str(weights.resolve()),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','4','-tb','4','-c','4096','-np','1'],stdout=log,stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('server exited')
                try:
                    if llm.request(port,'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.25)
            else:raise RuntimeError('health timeout')
            for i,r in enumerate(rows):
                prompt='<|im_start|>system\nAnswer the question using the passage. Give only the short answer, or unknown if the passage does not establish it.<|im_end|>\n<|im_start|>user\nPassage:\n'+r['text']+'\nPrevious questions:\n'+r['history']+'\nCurrent question: '+r['question']+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                start=time.perf_counter();v=llm.request(port,'completion',dict(prompt=prompt,n_predict=24,temperature=0,cache_prompt=True,stop=['<|im_end|>']));ms=(time.perf_counter()-start)*1000
                answer=v['content'].strip();em,f1=a.measure(answer,r['answer']);result.append(dict(mode='qwen',story=r['story'],turn=r['turn'],answer=answer,expected=r['answer'],em=em,f1=f1,ms=ms))
                if (i+1)%8==0:print('queries',i+1,flush=True)
        finally:p.terminate();p.wait(timeout=15)
    summary=[]
    for mode in ('v1','v2','qwen'):
        rs=[r for r in result if r['mode']==mode];v=dict(mode=mode,n=len(rs),exact=sum(r['em'] for r in rs),f1=sum(r['f1'] for r in rs)/len(rs),median_ms=statistics.median(r['ms'] for r in rs));print(json.dumps(v),flush=True);summary.append(v)
    with out.open('x',encoding='utf8') as f:json.dump(dict(summary=summary,records=result),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
