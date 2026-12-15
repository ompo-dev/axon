"""Freeze ScoNe contrast groups and capture Qwen probabilities on training text."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import runpy
import time
from urllib.request import urlopen

REV = 'b02532a2f4185c6118a57a148455e0750592d8c8'
ROOT = f'https://raw.githubusercontent.com/selenashe/ScoNe/{REV}'
FAMILIES = ('no_negation','one_not_scoped','one_scoped','one_scoped_one_not_scoped',
            'two_not_scoped','two_scoped')
HASHES = {
    'train': (
        '7eace991e9054b491918c176f5f038c7fed6eb0ac529a0ff0c7b713397a0672c',
        'f80d23ada21d3a8f2e04fd436774c92f8918ba73bf1f9183d3912f17648149e4',
        '1a9f0b3e931fe15d20fee63eb5e94a8b7d58cc195839ba4616d363f11c5d55b7',
        '51f4a4cd92695593bfb6a7788e08df620b637bda129037654c2130b20c7d871a',
        '88003396a41b5aeb0cbc47edaa73dc9581ba0fe7542d3572d1ba8c57dd3bed3e',
        'f394dfb47d5a487e0619d351df37978f56a0a61dae6dc72b8830900c19b78968'),
    'test': (
        '4027aa515f9225da7a3d598a3dff5b82d224850eaf0c28eea30e40eb3759963d',
        '7177ff1e8c86eed3c7d2e1b622add7d16e318a303f2e99393918f9bfd7336e43',
        '58d18c16f62c693c450e817aa5d291e83f92527e1aab823c466132a4f7ac22f6',
        'b76269f6bc1b6d4a5928647bb13a571b5f24a4b3adaccebadee4363f9cea0105',
        '46d347ced6e3a7428a13b70f24380ef7a57846327d862bc238955c8bc4d07ef2',
        '797f8ce23b3d7366352a399b855b8668c8e69154055bbd0547b3f1c82d7ef0ef'),
}
SEED = 314639


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(source, split):
    frames = {}
    base = {}
    for family, sha in zip(FAMILIES,HASHES[split],strict=True):
        path=source/split/(family+'.csv')
        if not path.exists():
            path.parent.mkdir(exist_ok=True,parents=True)
            with urlopen(f'{ROOT}/scone_nli/{split}/{family}.csv',timeout=40) as response:
                raw = response.read(300_000)
            if digest(raw) != sha:
                raise ValueError(path)
            with path.open('xb') as f:
                f.write(raw)
        raw=path.read_bytes()
        if digest(raw)!=sha:
            raise ValueError(f'{path}: {digest(raw)}')
        rows=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
        for row in rows:
            cid=row['']
            original=(row['sentence1'],row['sentence2'])
            if base.setdefault(cid,original)!=original:
                raise ValueError('base texts differ between members')
            label=row.get('gold_label_edited') or row['gold_label']
            if label not in ('entailment','neutral'):
                raise ValueError(label)
            frames.setdefault(cid,[]).append(dict(id=f'{split}-{family}-{cid}',group=cid,
                family=family,premise=row.get('sentence1_edited') or row['sentence1'],
                hypothesis=row.get('sentence2_edited') or row['sentence2'],label=int(label=='entailment')))
    if any(len(v)!=len(FAMILIES) for v in frames.values()):
        raise ValueError('incomplete contrast set')
    return frames,base


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--server',required=True,type=Path)
    parser.add_argument('--groups',type=int,default=64)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--model-sha256')
    args=parser.parse_args()
    if not 16<=args.groups<=160:
        parser.error('groups')
    if bool(args.model) != bool(args.model_sha256) or (
            args.model_sha256 and not re.fullmatch(r'[a-f0-9]{64}',args.model_sha256)):
        parser.error('A custom GGUF requires its SHA-256')
    audit=runpy.run_path(str(Path(__file__).with_name('audit-m1-current-qwen.py')))
    save=audit['save']
    teacher=audit['module']('recipient-energy')['teacher']
    request=audit['module']('local-llm')['request']
    train,bases=load(args.source,'train')
    test,external_bases=load(args.source,'test')
    normal=lambda x:' '.join(re.findall(r"[^\W_]+",x.casefold()))
    def pair(p,h):
        return tuple(sorted((normal(p),normal(h))))
    unseen={pair(*v) for v in external_bases.values()}
    seen={pair(*v) for v in bases.values()}
    test_ids=[k for k,v in external_bases.items() if pair(*v) not in seen]
    test_pairs={pair(r['premise'],r['hypothesis']) for k in test_ids for r in test[k]}
    train_ids=[k for k,v in bases.items() if pair(*v) not in unseen
               and not any(pair(r['premise'],r['hypothesis']) in test_pairs for r in train[k])]
    rng=random.Random(SEED)
    candidates=rng.sample(sorted(train_ids),args.groups+32)
    dev_ids=candidates[:32]
    train_ids=candidates[32:]
    train_rows=[r for k in train_ids for r in train[k]]
    # Both candidate letters receive the same bias to expose their relative
    # likelihood. Alternate mappings to reduce preference for one token.
    def prepare(rows):
        turns=[]
        for j,r in enumerate(rows):
            yes,no=('A','B') if j%2==0 else ('B','A')
            prompt=audit['chat'](f'Premise: {r["premise"]}\nHypothesis: {r["hypothesis"]}\nAnswer:',
                'Determine whether the hypothesis necessarily follows from the premise. '
                f'Use {yes} for follows and {no} for does not follow. Output one letter.')
            turns.append(dict(id=r['id'],prompt=prompt,yes=yes,no=no))
        return turns
    external=[r for k in test_ids for r in test[k]]
    inputs=prepare(train_rows)
    reference_ids=random.Random(SEED+1).sample(sorted(test_ids),16)
    teacher_test=prepare([r for k in reference_ids for r in test[k]])
    model,model_hash=(args.model,args.model_sha256) if args.model else audit['MODELS']['qwen3.5-0.8b']
    with model.open('rb') as stream:
        if stream.read(4) != b'GGUF':
            raise ValueError('Unsupported teacher format')
    if audit['digest'](model) != model_hash:
        raise ValueError('Teacher file hash differs')
    args.output.mkdir()
    save(args.output/'train.json',train_rows)
    save(args.output/'dev.json',[r for k in dev_ids for r in train[k]])
    save(args.output/'reserve.json',external)
    save(args.output/'teacher-inputs.json',inputs)
    save(args.output/'teacher-reference-inputs.json',teacher_test)
    record_names=['train.json','dev.json','reserve.json','teacher-inputs.json','teacher-reference-inputs.json']
    save(args.output/'freeze.json',dict(revision=REV,license='CC0-1.0',sources=HASHES,
        script=audit['digest'](Path(__file__)),model=model_hash,server=audit['digest'](args.server),
        seed=SEED,excluded_base_groups=len(test)-len(test_ids),
        file_hashes={name:audit['digest'](args.output/name) for name in record_names},
        teacher_temperature=2,teacher_shared_bias=8,
        reserve_group_count=len(test_ids),training_group_count=len(train_ids),dev_group_count=len(dev_ids)))
    start=time.perf_counter()
    with teacher(args.server,model,args.output/'server.log') as port:
        codes={letter: request(port,'tokenize',dict(content=letter,add_special=False))['tokens']
               for letter in 'AB'}
        if any(len(v)!=1 for v in codes.values()) or len({v[0] for v in codes.values()})!=2:
            raise ValueError(codes)
        bias=[[v[0],8] for v in codes.values()]
        for filename, requests in [('teacher-train.jsonl',inputs),('teacher-reference.jsonl',teacher_test)]:
            with (args.output/filename).open('x',encoding='utf-8') as stream:
                missing=0
                for i,row in enumerate(requests,1):
                    response=request(port,'completion',dict(prompt=row['prompt'],
                        n_predict=1,temperature=2,n_probs=32,post_sampling_probs=True,top_k=0,top_p=1,
                        min_p=0,logit_bias=bias,cache_prompt=True,seed=SEED,
                        grammar=audit['grammar']('AB')))
                    logits=response['completion_probabilities'][0]['top_probs']
                    probs={r['token']:r['prob'] for r in logits if r['token'] in 'AB' and len(r['token'])==1}
                    p=probs.get(row['yes'])
                    n=probs.get(row['no'])
                    if p is None or n is None or not math.isfinite(p+n) or p+n<=0:
                        result=None
                        missing+=1
                    else:
                        result=p/(p+n)
                    stream.write(json.dumps(dict(id=row['id'],prob_entailment=result,codes=probs))+'\n')
                    stream.flush()
                    if i%48==0 or i==len(requests):
                        print(json.dumps(dict(path=filename,done=i,total=len(requests),missing=missing,
                                              seconds=time.perf_counter()-start)),flush=True)


if __name__=='__main__':
    main()
