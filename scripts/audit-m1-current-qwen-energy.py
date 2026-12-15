"""Alternate warm AXON and compact Qwen runs on the same relational inputs."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import statistics
import time

ORDERS=(('axon','qwen3-0.6b','qwen3.5-0.8b'),
        ('qwen3.5-0.8b','axon','qwen3-0.6b'),
        ('qwen3-0.6b','qwen3.5-0.8b','axon'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('campaign',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--server',type=Path,required=True)
    args=parser.parse_args()
    audit=runpy.run_path(str(Path(__file__).with_name('audit-m1-current-qwen.py')))
    read,save,digest=audit['read'],audit['save'],audit['digest']
    module=audit['module']
    teacher=module('recipient-energy')
    request=module('local-llm')['request']
    scorer=module('relational-event-native')['correct']
    memory=module('integrated-session')
    frozen=read(args.campaign/'freeze.json')
    for filename,hashvalue in frozen['file_hashes'].items():
        if digest(args.campaign/filename)!=hashvalue:
            raise ValueError('campaign drift')
    if digest(args.server)!=frozen['server']:
        raise ValueError('changed llama.cpp')
    original=read(args.campaign/'inputs.json')
    ref=read(args.campaign/'answers.json')
    prompts=read(args.campaign/'teacher-inputs.json')
    cases=[(row,tuple(prompt)) for row,prompt in zip(original,prompts,strict=True) if row['group']=='relational']
    if len(cases)!=24:
        raise ValueError('expected 24 cases')
    args.output.mkdir()
    save(args.output/'freeze.json',dict(campaign=digest(args.campaign/'freeze.json'),orders=ORDERS,
         native_probe=digest(memory['EXE']),raw_package_counter=True,axon_repeats=48,qwen_repeats=1))
    blocks=[]
    for name in list(os.environ):
        if name.startswith('AXON_'):
            del os.environ[name]
    with ExitStack() as stack:
        process=memory['Process']()
        stack.callback(process.close)
        counter=stack.enter_context(teacher['meter']())
        ports={}
        for model,(path,want) in audit['MODELS'].items():
            if digest(path)!=want:
                raise ValueError(model)
            port=stack.enter_context(teacher['teacher'](args.server,path,args.output/(model+'.log')))
            ports[model]=port
        def predict(engine,item):
            row,(prompt,codes,_) = item
            if engine=='axon':
                if process.q('reset')!={'ok':True}:
                    raise ValueError('reset')
                for j,line in enumerate(row['passage'].splitlines()):
                    process.observe(str(j),line)
                return process.ask(row['question']).get('value')
            opts=dict(prompt=prompt,grammar=codes,n_predict=18,temperature=0,
                      cache_prompt=True,stop=['<|im_end|>'])
            return request(ports[engine],'completion',opts)['content'].strip()
        for name in ORDERS[0]:
            predict(name,cases[0])
        for block,order in enumerate(ORDERS):
            for name in order:
                repeats=48 if name=='axon' else 1
                answers=[]
                def work():
                    hits=0
                    for _ in range(repeats):
                        for item in cases:
                            row,_=item
                            v=predict(name,item)
                            answers.append(v)
                            hits+=scorer(row['kind'],v,ref[row['id']])
                    return hits
                data=teacher['measure'](counter,work,len(cases)*repeats)
                stats=dict(engine=name,block=block,**data)
                blocks.append(stats)
                save(args.output/f'{block}-{name}.json',answers)
                print(json.dumps(stats),flush=True)
                time.sleep(.4)
    results={}
    for name in ORDERS[0]:
        samples=[x for x in blocks if x['engine']==name]
        results[name]=dict(energy_per_query=statistics.median(r['energy_counter_per_query'] for r in samples),
                           throughput=statistics.median(r['queries']/r['wall_seconds'] for r in samples),
                           correct=[r['correct'] for r in samples], queries=samples[0]['queries'])
    save(args.output/'report.json',dict(summary=results,blocks=blocks))
    print(json.dumps(results),flush=True)
    print('sha256',digest(args.output/'report.json'),flush=True)


if __name__=='__main__':
    main()
