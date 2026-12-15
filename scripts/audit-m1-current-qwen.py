"""Matched Windows CPU replay of AXON and two compact Qwen checkpoints."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import runpy
import statistics
import time

MEM = Path('.axon-memory')
SOURCE_NLI = '533cd0a169662834a5bcbb6c064472e52b549424f43164cd7eabc087bfd6e89c'
MODELS = {
    'qwen3-0.6b': (MEM/'m1-llm-control-20261214/Qwen3-0.6B-Q8_0.gguf',
                   '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'),
    'qwen3.5-0.8b': (MEM/'m1-qwen-current-tools/Qwen3.5-0.8B-Q8_0.gguf',
                     '49738991d8d1441056f9048043a518bf61ff8c83bb51eed9b621358f7797da30'),
}
LABELS = ('entailment','neutral','contradiction')
SEED = 618722


def module(name):
    return runpy.run_path(str(Path(__file__).with_name('audit-m1-'+name+'.py')))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path,value):
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False)


def compile_cases(out):
    nli_path=MEM/'m1-nan-nli.csv'
    label_path=MEM/'m1-babi-qwen-energy-constrained-v1/labels.json'
    relation_path=label_path.with_name('cases.json')
    retail_path=MEM/'m1-csv-qwen-plain-v1/inputs.json'
    if digest(nli_path)!=SOURCE_NLI:
        raise ValueError('unexpected NaN-NLI release')
    rng=random.Random(SEED)
    inputs,keys=[],{}
    # The stratified sample and all prompts are frozen before any inference.
    nli=list(csv.DictReader(io.StringIO(nli_path.read_text(encoding='utf-8-sig'))))
    for name in LABELS:
        selected=rng.sample([i for i,r in enumerate(nli) if r['label']==name],12)
        for i in selected:
            r=nli[i]
            cid=f'nli-{i}'
            inputs.append(dict(id=cid,group='negation',premise=r['premise'],hypothesis=r['hypothesis']))
            keys[cid]=r['label']
    for i,(r,value) in enumerate(zip(read(relation_path),read(label_path),strict=True)):
        cid=f'relation-{i}'
        inputs.append(dict(id=cid,group='relational',**r))
        keys[cid]=value
    cities=['Recife','Pelotas','Curitiba','Manaus','Santarem','Natal','Sorocaba','Santos','Belem','Aracaju','Teresina','Maceio']
    for i in range(24):
        cid=f'dialogue-{i}'
        pair=rng.sample(cities,2)
        stage=('ambiguity','selection','revision')[i%3]
        first,second=pair
        brand=f'Agency{i}'
        claims=[f'{brand} is based in {first}.',f'{brand} is based in {second}.']
        stated=f'{brand} is based in {rng.choice([c for c in cities if c not in pair])}.'
        pick=rng.randrange(2)
        inputs.append(dict(id=cid,group='clarification',stage=stage,claims=claims,pick=pick,
                           question=f'{brand} is based in [mask]',updated=stated,cities=pair))
        keys[cid]=dict(ambiguity='CLARIFY',selection=pair[pick].lower(),revision='STALE')[stage]
    # Retail prompts already used in the earlier CSV experiment. Native is
    # replayed from the corresponding immutable session batch, without retuning.
    retail_keys={r['id']:r['expected'] for r in read(retail_path.with_name('references.json'))}
    preserved=read(retail_path)
    for turn in (1,3,4,7,11):
        for r in rng.sample([r for r in preserved if r['turn']==turn],4):
            cid='csv-'+r['id']
            inputs.append(dict(id=cid,group='retail',turn=turn,raw=r['prompt']))
            keys[cid]=retail_keys[r['id']]
    rng.shuffle(inputs)
    save(out/'inputs.json',inputs)
    save(out/'answers.json',keys)
    return inputs,keys


def native(inputs,out):
    nli=module('entailment')
    memory=module('integrated-session')
    engine_id=digest(memory['EXE'])
    old=os.environ.copy()
    for key in list(os.environ):
        if key.startswith('AXON_'):
            del os.environ[key]
    frame=out/'frames.json'
    save(frame,[[['@','is','based','in','[mask]'],'base',4]])
    os.environ.update(AXON_EVIDENCE_ARBITRATION='1', AXON_INDEXED_FRAMES='1',
                      AXON_FRAME_PATH=str(frame.resolve()))
    results={}
    try:
        with ExitStack() as stack:
            classifier=nli['Process']('aligned',MEM/'m1-nan-transfer-v1/aligned.axen')
            stack.callback(classifier.close)
            session=memory['Process']()
            stack.callback(session.close)
            for r in inputs:
                group=r['group']
                start=time.perf_counter_ns()
                if group=='negation':
                    ans=classifier.q('predict',premise=r['premise'],hypothesis=r['hypothesis'])
                    val=None if ans.get('proposal') is None else LABELS[ans['proposal']['label']]
                elif group=='relational':
                    assert session.q('reset')['ok']
                    for index,line in enumerate(r['passage'].splitlines()):
                        session.observe(str(index),line)
                    val=session.ask(r['question']).get('value')
                elif group=='clarification':
                    assert session.q('reset')['ok']
                    session.observe('first',r['claims'][0],speaker='Alice')
                    session.observe('second',r['claims'][1],speaker='Bob')
                    review=session.q('review',scope=1,speaker='',question=r['question'],k=1)
                    if r['stage']=='ambiguity':
                        val='CLARIFY' if review['response']['kind']=='clarification' else None
                    elif review['ticket'] is None:
                        val=None
                    else:
                        if r['stage']=='revision':
                            assert session.q('revise',id='first',text=r['updated'])['ok']
                        res=session.q('select',scope=1,speaker='',ticket=review['ticket'],choice=r['pick'])
                        val=res.get('selected',{}).get('value')
                        if r['stage']=='revision' and res=={'error':'selection rejected'}:
                            val='STALE'
                else:
                    original=r['id'].removeprefix('csv-')
                    index,turn=map(int,original.split('-'))
                    rows=read(MEM/'m1-focus-csv-v1'/f'integrated-{index}-predictions.json')
                    row=rows[turn]['actual']
                    val=str(row['value']['value']) if row['status']=='answer' else row['status']
                ms=(time.perf_counter_ns()-start)/1e6 if group!='retail' else None
                results[r['id']]=dict(answer=val,ms=ms)
    finally:
        os.environ.clear()
        os.environ.update(old)
    save(out/'axon.json',results)
    return results,engine_id


def grammar(values):
    return 'root ::= ' + ' | '.join(json.dumps(v) for v in values)


def chat(text, system):
    return (f'<|im_start|>system\n{system}<|im_end|>\n'
            f'<|im_start|>user\n{text}<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')


def qwen_prompt(row,position,nli_demos,relations):
    group=row['group']
    if group=='negation':
        labels=LABELS[position%3:]+LABELS[:position%3]
        letter=dict(zip('ABC',labels,strict=True))
        inverse={v:k for k,v in letter.items()}
        examples=''.join(f'Premise: {r["premise"]}\nHypothesis: {r["hypothesis"]}\nAnswer: {inverse[LABELS[r["label"]]]}\n\n'
                         for r in nli_demos)
        system=('Classify each final sentence pair. Entailment means necessarily follows. '
                'Contradiction means inconsistent. Neutral means neither. Use a single code. '
                + ', '.join(f'{k}={v}' for k,v in letter.items())+'.')
        prompt=chat(examples+f'Premise: {row["premise"]}\nHypothesis: {row["hypothesis"]}',system)
        return prompt,grammar('ABC'),letter
    if group=='relational':
        demo,codes=relations[row['kind']]
        prompt=chat(demo+f'{row["passage"]}\nQuestion: {row["question"]}',
                    'Answer the final question with the shortest answer. Separate multiple items by commas.')
        return prompt,codes,{}
    if group=='clarification':
        text='Alice: '+row['claims'][0]+'\nBob: '+row['claims'][1]+f'\nQuestion: {row["question"]}\n'
        if row['stage']!='ambiguity':
            actor=('Alice','Bob')[row['pick']]
            text+=f'The system asked which report to use. The user selected {actor}.'
        if row['stage']=='revision':
            text+=f'\nBefore selecting, Alice revised her report to: {row["updated"]}'
        system=('If reports disagree and the user has not selected a source, answer CLARIFY. '
                'When a user selects, return only the city from that source, in lowercase. '
                'If any report was revised after the prompt for clarification, the selection is invalid. Answer STALE.')
        return chat(text,system),grammar(['CLARIFY','STALE',*(x.lower() for x in row['cities'])]),{}
    return row['raw'],'root ::= ("-"? [0-9]+ | "conflict" | "unit-mismatch")',{}


def metrics(raw,inputs,keys):
    equals=module('relational-event-native')['correct']
    report={}
    for group in sorted({r['group'] for r in inputs}):
        subset=[r for r in inputs if r['group']==group]
        correct=0
        faults=Counter()
        elapsed=[]
        for r in subset:
            a=raw[r['id']]
            expected=keys[r['id']]
            got=a['answer']
            match=equals(r['kind'],got,expected) if group=='relational' else expected==got
            correct+=int(match)
            if not match:
                faults[str(got)]+=1
            if a['ms'] is not None:
                elapsed.append(a['ms'])
        report[group]=dict(correct=correct,total=len(subset),median_ms=statistics.median(elapsed) if elapsed else None,
                           unexpected=dict(faults.most_common(5)))
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--server',required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    inputs,keys=compile_cases(args.output)
    nli=module('entailment')['load']()['TRAIN']
    nli_demos=[min((r for r in nli if r['label']==j),key=lambda r:len(r['premise'])+len(r['hypothesis'])) for j in range(3)]
    events=module('relational-events')['g']
    relations={}
    for kind in ('object','chain','count','list'):
        pool=sorted(events.load(kind+'-train'),key=lambda r:len(r['passage']))
        picks=[pool[0],next(r for r in pool if r['answer']!=pool[0]['answer'])]
        demo=''.join(f'{r["passage"]}\nQuestion: {r["question"]}\nAnswer: {r["answer"]}\n\n' for r in picks)
        relations[kind]=(demo,grammar(sorted({r['answer'] for r in pool})))
    prompts=[qwen_prompt(r,i,nli_demos,relations) for i,r in enumerate(inputs)]
    save(args.output/'teacher-inputs.json',prompts)
    for name,(path,expected) in MODELS.items():
        if digest(path)!=expected:
            raise ValueError('unexpected Qwen weights '+name)
    save(args.output/'freeze.json',dict(seed=SEED,models={k:v[1] for k,v in MODELS.items()},
        runner=digest(Path(__file__)), server=digest(args.server),
        file_hashes={f:digest(args.output/f) for f in ['inputs.json','answers.json','teacher-inputs.json']},
        used_cases='NaN-NLI, prior bAbI and CSV, new synthetic clarification', teacher_shots='3 NLI, 2 bAbI, none otherwise'))
    results,engine=native(inputs,args.output)
    report={'axon':metrics(results,inputs,keys)}
    print(json.dumps(dict(engine='axon',groups=report['axon'])),flush=True)
    tool=module('recipient-energy')
    request=module('local-llm')['request']
    for name,(model,_) in MODELS.items():
        results={}
        with tool['teacher'](args.server,model,args.output/(name+'-server.log')) as port:
            opts=dict(prompt=chat('Reply A.','Output the requested letter.'),n_predict=5,temperature=0,
                      grammar=grammar('ABC'),cache_prompt=True)
            request(port,'completion',opts)
            with (args.output/(name+'-responses.jsonl')).open('x',encoding='utf8') as log:
                for row,(prompt,codes,mapping) in zip(inputs,prompts,strict=True):
                    opts=dict(prompt=prompt,grammar=codes,n_predict=18,temperature=0,cache_prompt=True,
                              stop=['<|im_end|>'])
                    start=time.perf_counter_ns()
                    raw=request(port,'completion',opts)
                    ms=(time.perf_counter_ns()-start)/1e6
                    response=raw['content'].strip()
                    data=dict(answer=mapping.get(response,response),ms=ms,raw=response,
                              timings=raw.get('timings'))
                    results[row['id']]=data
                    log.write(json.dumps(dict(id=row['id'],**data))+'\n')
                    log.flush()
        report[name]=metrics(results,inputs,keys)
        print(json.dumps(dict(engine=name,groups=report[name])),flush=True)
    summary=dict(native_binary=engine,engines=report)
    save(args.output/'report.json',summary)
    print('sha256',digest(args.output/'report.json'),flush=True)


if __name__=='__main__':
    main()
