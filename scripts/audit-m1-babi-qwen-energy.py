"""Measure package energy for native relation inference and Qwen on the same text."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import statistics

ROOT = Path('.axon-memory/m1-babi-state-20261214')
MODEL_SHA = '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
SHA = 'f299f107d9ba587eb0fccab230edbe2bb80499f17b54382dcc430c7a666b3433'


def script(name):
    return runpy.run_path(str(Path(__file__).with_name(name+'.py')))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path, data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--constrained',action='store_true')
    args=parser.parse_args()
    labels_file=ROOT/'relations-v2/records.json'
    if digest(labels_file)!=SHA:
        raise ValueError('unexpected corpus')
    all_rows=json.loads(labels_file.read_bytes())
    rng=random.Random(427169)
    groups={k:[r for r in all_rows if r['kind']==k] for k in ('object','chain','count','list')}
    examples={k:rng.sample(v,6) for k,v in groups.items()}
    selected=[r for vv in examples.values() for r in vv]
    cases=[{k:r[k] for k in ('kind','passage','question')} for r in selected]
    settings={}
    if args.constrained:
        learn=script('audit-m1-relational-events')['g']
        for name in groups:
            pool=sorted(learn.load(name+'-train'),key=lambda r:len(r['passage']))
            picks=[pool[0],next(r for r in pool if r['answer']!=pool[0]['answer'])]
            demo=''.join(f'{r["passage"]}\nQuestion: {r["question"]}\nAnswer: {r["answer"]}\n\n'
                         for r in picks)
            grammar='root ::= '+' | '.join(json.dumps(v) for v in sorted({r['answer'] for r in pool}))
            settings[name]=(demo,grammar)
    labels=[r['answer'] for r in selected]
    native_module=script('audit-m1-integrated-session')
    energy=script('audit-m1-recipient-energy')
    llm=script('audit-m1-local-llm')
    relations=script('audit-m1-relational-event-native')
    model=llm['ROOT']/'Qwen3-0.6B-Q8_0.gguf'
    exe=next((llm['ROOT']/'llama').rglob('llama-server.exe'))
    if digest(model)!=MODEL_SHA:
        raise ValueError('unexpected Qwen model')
    orders=(('axon','qwen'),('qwen','axon'),('axon','qwen'))
    rounds={'axon':48,'qwen':1}
    args.directory.mkdir()
    save(args.directory/'cases.json',cases)
    save(args.directory/'labels.json',labels)
    save(args.directory/'freeze.json',dict(source=SHA, qwen=MODEL_SHA, orders=orders, repeats=rounds,
         native=digest(native_module['EXE']),server=digest(exe),seed=427169,qwen_constraints=settings,
         inputs=digest(args.directory/'cases.json'),gold=digest(args.directory/'labels.json')))
    for key in list(os.environ):
        if key.startswith('AXON_'):
            del os.environ[key]
    native=native_module['Process']()
    def axon(r):
        if native.q('reset')!={'ok':True}:
            raise RuntimeError('reset')
        for i,line in enumerate(r['passage'].splitlines()):
            native.observe(str(i),line)
        return native.ask(r['question']).get('value')
    blocks=[]
    try:
        with energy['teacher'](exe,model,args.directory/'server.log') as port, energy['meter']() as sample:
            def qwen(r):
                examples,grammar=settings.get(r['kind'],('',None))
                prompt=('<|im_start|>system\nAnswer only the final question, with the shortest '
                        'exact answer. Separate multiple answers by commas.<|im_end|>\n'
                        f'<|im_start|>user\n{examples}{r["passage"]}\n{r["question"]}'
                        '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
                opts=dict(prompt=prompt,temperature=0,n_predict=22,cache_prompt=True,
                          stop=['<|im_end|>','\n'])
                if grammar:
                    opts['grammar']=grammar
                result=llm['request'](port,'completion',opts)
                return result['content'].strip()
            axon(cases[0])
            qwen(cases[0])
            for i,order in enumerate(orders):
                for name in order:
                    respond=axon if name=='axon' else qwen
                    outputs=[]
                    def workload():
                        for _ in range(rounds[name]):
                            outputs.extend(respond(r) for r in cases)
                        return sum(relations['correct'](r['kind'],v,g)
                                   for r,v,g in zip(cases*rounds[name],outputs,labels*rounds[name],strict=True))
                    block=energy['measure'](sample,workload,len(cases)*rounds[name])
                    blocks.append(dict(run=i,engine=name,**block))
                    save(args.directory/f'{i}-{name}-outputs.json',outputs)
                    print(json.dumps(blocks[-1]),flush=True)
    finally:
        native.close()
    report={}
    for name in rounds:
        items=[r for r in blocks if r['engine']==name]
        report[name]=dict(correct=[r['correct'] for r in items], queries=items[0]['queries'],
                          median_counter_per_request=statistics.median(r['energy_counter_per_query'] for r in items),
                          median_throughput=statistics.median(r['queries']/r['wall_seconds'] for r in items))
    save(args.directory/'results.json',dict(summary=report, blocks=blocks))
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    main()
