"""Full-source coverage diagnostic, including words absent from the tissue.

Edits are induced from labelled calibration pairs. No teacher weights or
vocabulary lookup are required to synthesize a spelling. Semantic fallback
uses the frozen tissue if both calibration and query are representable.
Both public corpora were already inspected, so this is not a fresh holdout.
"""
import importlib.util
import json
from pathlib import Path
import random
import numpy as np
spec=importlib.util.spec_from_file_location('c',Path(__file__).with_name('audit-m1-tissue-composition.py'));c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
t=c.t;OUT=t.ROOT/'open-composition-clean'

def candidates(rules,w):
    votes={}
    for r in rules:
        y=c.apply(r,w)
        if y is None or y==w or not y.isalpha():continue
        q=100*r[4]//(r[5]+1);votes[y]=max(votes.get(y,0),q)
    return sorted(votes,key=lambda y:(-votes[y],y))[:5]
def run(groups,words,mem,lang):
    idx={w:i for i,w in enumerate(words)};records=[];programs={};summary=[]
    for key,pairs in sorted(groups.items()):
        pairs={x:{y for y in ys if y.strip()} for x,ys in pairs.items() if x.strip()};pairs={x:ys for x,ys in pairs.items() if ys}
        ids=sorted(pairs);random.Random(314159).shuffle(ids)
        if len(ids)<12:continue
        fit=ids[:min(10,len(ids)//3)];valid=ids[len(fit):len(fit)+max(3,len(ids)//5)];test=ids[len(fit)+len(valid):]
        seeds=[(x,min(pairs[x])) for x in fit];rules=c.edits(seeds);known=[(idx[x],idx[y]) for x,y in seeds if x in idx and y in idx]
        rule=t.relation(mem,known) if known else None
        configs=[(0,0,1),(1,0,1),(2,0,1),(1,1,1),(1,2,1),(2,1,1),(0,1,1),(1,1,2)]
        def semantic(w,config):
            return [words[i] for i in t.rank(mem,idx[w],rule,config)] if rule is not None and w in idx else []
        config=max(configs,key=lambda p:sum(bool((v:=semantic(x,p))) and v[0] in pairs[x] for x in valid))
        def choose(w,route):
            e=candidates(rules,w)
            if route=='open-edit':return e
            if route=='open-semantic':return semantic(w,config)
            return e or semantic(w,config)
        route=max(('open-semantic','open-edit','open-fallback'),key=lambda r:sum(bool((v:=choose(x,r))) and v[0] in pairs[x] for x in valid))
        programs[key]=dict(examples=seeds,config=config,route=route,edits=rules)
        n=correct=emitted=oov=oc=0
        for w in test:
            v=choose(w,route);ok=bool(v) and v[0] in pairs[w];n+=1;correct+=ok;emitted+=bool(v);oov+=w not in idx;oc+=ok and w not in idx
            records.append(dict(relation=key,word=w,expected=sorted(pairs[w]),predicted=v))
        row=dict(event='relation',language=lang,relation=key,route=route,fit=len(fit),validation=len(valid),test=n,correct=correct,emitted=emitted,oov=oov,oov_correct=oc);summary.append(row);t.emit(**row)
    (OUT/f'{lang}-programs.json').write_text(json.dumps(programs,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    (OUT/f'{lang}-records.json').write_text(json.dumps(records,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    t.emit(event='summary',language=lang,families=len(summary),**{k:sum(r[k] for r in summary) for k in ('fit','validation','test','correct','emitted','oov','oov_correct')},program_bytes=(OUT/f'{lang}-programs.json').stat().st_size)
def main():
    OUT.mkdir(exist_ok=False);words,mem=t.restore();run(t.corpus(),words,mem,'en')
    groups={}
    for path,size,sha in c.FILES:
        b=(c.OUT/Path(path).name).read_bytes();pairs={}
        for line in b.decode('utf-8-sig').splitlines():
            if not line.strip():continue
            x,y=line.split('\t',1);pairs.setdefault(x.strip().casefold(),set()).update(z.strip().casefold() for z in y.split('/'))
        groups[Path(path).stem]=pairs
    run(groups,words,mem,'es')
if __name__=='__main__':main()
