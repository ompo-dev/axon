"""Real local Qwen3-0.6B control on the consumed ROPES group holdout.

Same passage/question, no answer references in prompts. AXON has domain-specific
supervision; Qwen has pretrained knowledge. This is not a matched training or
functional-distillation result. Do not compare speed at unequal answer quality.
"""
import hashlib,importlib.util,json,statistics,sys,time
from pathlib import Path
s=importlib.util.spec_from_file_location('domain',Path(__file__).with_name('audit-m1-ropes-domain-learning.py'));d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
ROOT=d.ROOT;OUT=ROOT/'qwen-control-v1';a=d.a.a;SEED=931731
def main():
    OUT.mkdir();sys.path.insert(0,str(d.a.SOURCE/'.axon-memory/m1-grounded-language-20261211/arrow-cpu'));import pyarrow.parquet as pq
    manifest=json.loads((ROOT/'frozen.json').read_bytes());prior=json.loads((ROOT/'results.json').read_bytes());source=ROOT/'train.parquet';assert a.digest(source)==d.SHA
    hold=set(manifest['test_ids']);raw=[r for r in pq.read_table(source).to_pylist() if r['id'] in hold];assert len(raw)==len(hold)==1024
    chosen=[];counts={}
    for r in sorted(raw,key=lambda r:d.digest(f"{SEED}:{r['id']}".encode())):
        key=d.key(r)
        if counts.get(key,0)>=2:continue
        chosen.append(d.row(r,'full'));counts[key]=counts.get(key,0)+1
        if len(chosen)==48:break
    assert len(chosen)==48
    settings=dict(n_predict=24,temperature=0,cache_prompt=True,stop=['<|im_end|>'],seed=SEED)
    protocol=dict(seed=SEED,settings=settings,model_sha256=a.MODEL_SHA,prior=a.digest(ROOT/'results.json'),manifest=a.digest(ROOT/'frozen.json'),sample=[dict(id=r['id'],input_sha256=d.digest((r['text']+'\0'+r['question']).encode())) for r in chosen],scope='Consumed 48-row diagnostic, max 2 per background; real local CPU Qwen, no gold in prompt. No retraining.');print('protocol',a.save(OUT/'protocol.json',protocol),flush=True)
    a.llm.ROOT=d.a.SOURCE/'.axon-memory/m1-llm-control-20261214';records=[]
    for mode in ('full','situation','question'):
        by_id={r['id']:r for r in prior['records'][mode]}
        for r in chosen:
            v=by_id[r['id']];assert v['references']==r['references'];records.append(v)
    with a.teacher(OUT) as port,(OUT/'qwen-raw.jsonl').open('x',encoding='utf8') as stream:
        for i,r in enumerate(chosen,1):
            start=time.perf_counter_ns();response=a.llm.request(port,'completion',dict(settings,prompt=a.qwen_prompt(r)));us=(time.perf_counter_ns()-start)/1000
            record=a.scored('qwen-0.6b','ropes',r,response['content'].strip(),us,token_limit=response.get('stopped_limit',False));records.append(record);stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
            if i%8==0:print('qwen',i,flush=True)
    summary=a.summarize(records);print(json.dumps(summary),flush=True);print('receipt',a.save(OUT/'results.json',dict(summary=summary,records=records)),flush=True)
if __name__=='__main__':main()
