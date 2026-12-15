"""Matched local Qwen on the same frozen NaN-NLI rows used by AXON."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import runpy

LABELS=('entailment','neutral','contradiction')
MODEL_SHA='9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('campaign',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--few-shot',action='store_true')
    args=parser.parse_args()
    freeze=read(args.campaign/'freeze.json')
    raw=args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=freeze['source']:
        raise ValueError('NaN source')
    # All previously frozen IDs, including in-domain misses and long examples.
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    ids=freeze['test']
    inputs=[dict(id=i,premise=rows[int(i)]['premise'],hypothesis=rows[int(i)]['hypothesis']) for i in ids]
    args.output.mkdir()
    save(args.output/'inputs.json',inputs)
    llm=runpy.run_path(str(Path(__file__).with_name('audit-m1-local-llm.py')))
    meter=runpy.run_path(str(Path(__file__).with_name('audit-m1-recipient-energy.py')))
    model=llm['ROOT']/'Qwen3-0.6B-Q8_0.gguf'
    exe=next((llm['ROOT']/'llama').rglob('llama-server.exe'))
    with model.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=MODEL_SHA:
            raise ValueError('Qwen model')
    demos=[]
    if args.few_shot:
        nli=runpy.run_path(str(Path(__file__).with_name('audit-m1-entailment.py')))
        train=nli['load']()['TRAIN']
        demos=[min((r for r in train if r['label']==j),key=lambda r:len(r['premise'])+len(r['hypothesis'])) for j in range(3)]
    grammar='root ::= '+' | '.join(json.dumps(x) for x in ('ABC' if args.few_shot else LABELS))
    save(args.output/'freeze.json',dict(campaign=hashlib.sha256((args.campaign/'freeze.json').read_bytes()).hexdigest(),
                                        inputs=hashlib.sha256((args.output/'inputs.json').read_bytes()).hexdigest(),
                                        grammar=grammar,model=MODEL_SHA,demos=demos))
    labels=[]
    with meter['teacher'](exe,model,args.output/'server.log') as port, \
         (args.output/'responses.jsonl').open('x',encoding='utf8') as out:
        for i,r in enumerate(inputs):
            mapping=dict(zip('ABC',LABELS[i%3:]+LABELS[:i%3],strict=True))
            inverse={v:k for k,v in mapping.items()}
            guide=(' Codes: '+', '.join(f'{k} = {v}' for k,v in mapping.items())+'.') if args.few_shot else ''
            labelled=''.join(f'Premise: {x["premise"]}\nHypothesis: {x["hypothesis"]}\nAnswer: {inverse[LABELS[x["label"]]]}\n\n' for x in demos)
            prompt=('<|im_start|>system\nClassify whether the hypothesis necessarily follows '
                    'from the premise (entailment), conflicts with it (contradiction), or '
                    f'neither (neutral). Reply using only the requested code or label.{guide}<|im_end|>\n'
                    f'<|im_start|>user\n{labelled}Premise: {r["premise"]}\nHypothesis: {r["hypothesis"]}'
                    '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
            v=llm['request'](port,'completion',dict(prompt=prompt,temperature=0,cache_prompt=True,
                             n_predict=12,stop=['<|im_end|>'],grammar=grammar))
            answer=v['content'].strip()
            label=mapping.get(answer,answer) if args.few_shot else answer
            labels.append(label)
            out.write(json.dumps(dict(id=r['id'],label=label))+'\n')
            out.flush()
    expected=[rows[int(i)]['label'] for i in ids]
    report=dict(total=len(ids),qwen=sum(g==p for g,p in zip(expected,labels,strict=True)))
    for mode in ('aligned','scoped'):
        scored=read(args.campaign/(mode+'-predictions.json'))['external']
        if [r['id'] for r in scored]!=ids:
            raise ValueError('native comparison IDs')
        report[mode]=sum(r['correct'] for r in scored)
    save(args.output/'report.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
