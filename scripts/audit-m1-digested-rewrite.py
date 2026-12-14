"""Induce executable string transformations from digested relation candidates.

No test target enters induction. A fixed half of the reserved source words
supplies unverified pseudo-examples; the other half is evaluated without
querying their stored candidate edges. Compare calibration alone.
This is a post-hoc diagnostic on the already-used Google analogy dataset.
"""
from collections import Counter,defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import time

spec=importlib.util.spec_from_file_location('matched',Path(__file__).with_name('audit-m1-relational-vs-qwen.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ROOT=m.ROOT

def learn(pairs):
    votes=defaultdict(Counter)
    for x,y in pairs:
        shared=0
        while shared<min(len(x),len(y)) and x[shared]==y[shared]:shared+=1
        # Discover trailing replacements, with up to three preserved
        # context characters. No English suffix list is supplied.
        if shared<2 or len(x)-shared>5 or len(y)-shared>6:continue
        for i in range(max(2,shared-3),shared+1):votes[x[i:]][y[i:]]+=1
    return {k:c.most_common(1)[0][0] for k,c in votes.items() if sum(c.values())>=2 and len(c)==1}

def apply(rules,word):
    keys=[k for k in rules if word.endswith(k) and len(word)-len(k)>=2]
    if not keys:return None
    k=max(keys,key=len);return word[:len(word)-len(k)]+rules[k]

def main():
    start=time.perf_counter();fit,_=m.calibration();data=json.loads((ROOT/'controlled/records.json').read_text(encoding='utf-8'));out=ROOT/'rewrites';out.mkdir(exist_ok=False)
    rows=[];models={}
    for relation in fit:
        if not relation.startswith('gram'):continue
        a=[r for r in data if r['relation']==relation];random.Random(20261214).shuffle(a);pseudo,hold=a[:len(a)//2],a[len(a)//2:]
        seeds=fit[relation];direct=learn(seeds);mixed=learn(seeds+[(r['source'],r['predicted'][0]) for r in pseudo]);models[relation]=mixed
        for r in hold:
            for name,model in [('seed',direct),('digested',mixed)]:
                v=apply(model,r['source']);rows.append(dict(relation=relation,method=name,word=r['source'],answer=v,expected=r['expected'],correct=v in r['expected']))
        m.llm.emit(event='relation',relation=relation,pseudo=len(pseudo),held=len(hold),seed_rules=len(direct),digested_rules=len(mixed),seed_correct=sum(apply(direct,r['source']) in r['expected'] for r in hold),digested_correct=sum(apply(mixed,r['source']) in r['expected'] for r in hold))
    b=json.dumps(models,ensure_ascii=False,separators=(',',':')).encode();(out/'rules.json').write_bytes(b);(out/'records.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    for name in ('seed','digested'):
        a=[r for r in rows if r['method']==name];m.llm.emit(event='summary',method=name,n=len(a),accepted=sum(r['answer'] is not None for r in a),correct=sum(r['correct'] for r in a),bytes=len(b) if name=='digested' else None)
    m.llm.emit(event='completed',seconds=time.perf_counter()-start,sha256=hashlib.sha256(b).hexdigest())
if __name__=='__main__':main()
