"""Compose discrete relation programs with acquired orthographic edits.

Select routing from calibration/validation only. English BATS is a consumed
diagnostic; Spanish MATS files are a new reserve of relation families.
No source-specific answer cache or external teacher execution.
"""
from collections import Counter
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import time
from urllib.parse import quote
from urllib.request import urlopen
import numpy as np

spec=importlib.util.spec_from_file_location('tissue',Path(__file__).with_name('audit-m1-relational-tissue.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
ROOT=t.ROOT
OUT=ROOT/'composition'
REV='76845154f1f92b25f6a30556d7132ca75bca3087'
FILES=[
('1_Inflectional_morphology/I01 [noun - plural1].txt',810,'b9a0ab0667d4dfc4b81d9f3543e37bd0865adbd4'),
('1_Inflectional_morphology/I03 [adj_masc - adj_fem].txt',855,'bbdd093ae057a345a63f81a636b66c38b2ba8778'),
('1_Inflectional_morphology/I05 [verb_inf - 3pSg].txt',845,'0c354bd593c927fad1d9c7aa86311a938c5ca1f5'),
('1_Inflectional_morphology/I06 [verb_inf - gerund].txt',1023,'61fe68d9be3143e8409f06fcc181a92a502f1997'),
('2_Derivational_morphology/D02 [neg+adj].txt',1036,'25dfded7a049ed3aed190888771f639e8f36b0ff'),
('2_Derivational_morphology/D03 [adj+mente].txt',1105,'39fa7c798d4087dfdab6bc82709c43d02bb4d5fe'),
('2_Derivational_morphology/D06 [re+verb].txt',980,'02dd28e8bf1e94ae75df51021ea788645f062996'),
('3_Encyclopedic_semantics/E01 [country - capital].txt',774,'04406432d84ed83ab02df852f85c099673d400d9'),
('3_Encyclopedic_semantics/E02 [country - language].txt',1003,'d3d20aa74f8562581e2711cdadf20a634e029967'),
('3_Encyclopedic_semantics/E09 [things - color].txt',979,'300344d3aee3f27030bed4631a2ea7a7799dca8c'),
('4_Lexicographic_semantics/L08 [synonyms - exact].txt',1091,'40d9070f25f10a5dde57b1447e0d14649d1fc3f1'),
('4_Lexicographic_semantics/L10 [antonyms - binary].txt',868,'e1eed6f1e3a5e6720e1d2ca6717d9a27ff83fb33')]

def edits(pairs):
    candidates=set()
    for x,y in pairs:
        match=difflib.SequenceMatcher(None,x,y,autojunk=False).find_longest_match()
        if match.size<2 or 2*match.size<min(len(x),len(y)):continue
        # Keep 0..2 matching boundary characters as optional conditions.
        for left in range(min(2,match.size-2)+1):
            for right in range(min(2,match.size-left-2)+1):
                i,j=match.a+left,match.b+left;k,l=match.a+match.size-right,match.b+match.size-right
                r=(x[:i],y[:j],x[k:],y[l:])
                if r[0]!=r[1] or r[2]!=r[3]:candidates.add(r)
    out=[]
    for r in sorted(candidates):
        correct=wrong=0
        for x,y in pairs:
            z=apply(r,x)
            if z is not None:correct+=z==y;wrong+=z!=y
        if correct:out.append([*r,correct,wrong])
    return out
def apply(rule,w):
    a,b,c,d=rule[:4]
    if not w.startswith(a) or not w.endswith(c) or len(w)<len(a)+len(c)+2:return None
    return b+w[len(a):len(w)-len(c) if c else len(w)]+d
def edit_candidates(rules,w,idx):
    votes={}
    for r in rules:
        y=apply(r,w)
        if y is None or y==w or y not in idx:continue
        # Precision-aware integer evidence; max per result avoids rewarding
        # a candidate for duplicated boundary conditions.
        quality=100*r[4]//(r[5]+1)
        i=idx[y];votes[i]=max(votes.get(i,0),quality)
    return votes
def rank(mem,x,rule,config,edits,words,idx,route):
    delta,target,n=rule
    weight=config[0]*delta+config[1]*target;weight=weight.copy();weight[mem[x]]+=config[2]*n
    s=weight[mem].sum(1);s[x]=-1_000_000_000
    v=edit_candidates(edits,words[x],idx)
    if route=='edit':
        if v:return sorted(v,key=lambda i:(-v[i],-s[i],i))[:5]
    if route=='hybrid':
        for i,q in v.items():s[i]+=q*n//20
    return np.argsort(-s,kind='stable')[:5].tolist()
def spanish():
    groups={}
    for path,size,sha in FILES:
        url='https://raw.githubusercontent.com/ATILF-UMR7118/MATS/'+REV+'/dataset/es/'+quote(path)
        with urlopen(url,timeout=30) as f:b=f.read(size+1)
        assert len(b)==size and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==sha
        (OUT/(Path(path).name)).write_bytes(b)
        t.emit(event='mats_source',path=path,sha256=hashlib.sha256(b).hexdigest())
        pairs={}
        for line in b.decode('utf-8-sig').splitlines():
            if not line.strip():continue
            x,y=line.split('\t',1);pairs.setdefault(x.strip().casefold(),set()).update(z.strip().casefold() for z in y.split('/'))
        groups[Path(path).stem]=pairs
    return groups
def evaluate(groups,words,mem,language):
    idx={w:i for i,w in enumerate(words)};programs={};records=[];results=[]
    configs=[(0,0,1),(1,0,1),(2,0,1),(1,1,1),(1,2,1),(2,1,1),(0,1,1),(1,1,2)]
    for key,pairs in sorted(groups.items()):
        matched={idx[x]:{idx[y] for y in ys if y in idx} for x,ys in pairs.items() if x in idx};matched={x:y for x,y in matched.items() if y};ids=sorted(matched);random.Random(314159).shuffle(ids)
        if len(ids)<12:t.emit(event='skip',language=language,relation=key,total=len(pairs),covered=len(ids));continue
        fit=ids[:min(10,len(ids)//3)];valid=ids[len(fit):len(fit)+max(3,len(ids)//5)];test=ids[len(fit)+len(valid):]
        examples=[(x,min(matched[x])) for x in fit];seeds=[(words[x],words[y]) for x,y in examples];r=t.relation(mem,examples);rules=edits(seeds)
        config=max(configs,key=lambda c:sum(t.rank(mem,x,r,c)[0] in matched[x] for x in valid))
        route=max(('tissue','edit','hybrid'),key=lambda z:sum(rank(mem,x,r,config,rules,words,idx,z)[0] in matched[x] for x in valid))
        programs[key]=dict(examples=seeds,config=config,route=route,edits=rules)
        n_ok=n5=plain=spelling=0
        for x in test:
            p=rank(mem,x,r,config,rules,words,idx,route);q=t.rank(mem,x,r,config);v=edit_candidates(rules,words[x],idx);only=min(v,key=lambda i:(-v[i],i)) if v else -1
            n_ok+=p[0] in matched[x];n5+=any(y in matched[x] for y in p);plain+=q[0] in matched[x];spelling+=only in matched[x]
            records.append(dict(relation=key,word=words[x],expected=[words[y] for y in sorted(matched[x])],predicted=[words[y] for y in p]))
        result=dict(event='relation',language=language,relation=key,total=len(pairs),covered=len(ids),fit=len(fit),validation=len(valid),test=len(test),route=route,correct=n_ok,top5=n5,tissue=plain,spelling=spelling);results.append(result);t.emit(**result)
    (OUT/(language+'-programs.json')).write_text(json.dumps(programs,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    (OUT/(language+'-records.json')).write_text(json.dumps(records,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    t.emit(event='summary',language=language,families=len(results),**{k:sum(r[k] for r in results) for k in ('total','covered','fit','validation','test','correct','top5','tissue','spelling')},program_bytes=(OUT/(language+'-programs.json')).stat().st_size)
def main():
    OUT.mkdir(exist_ok=True);words,mem=t.restore()
    evaluate(t.corpus(),words,mem,'en');evaluate(spanish(),words,mem,'es')
if __name__=='__main__':main()
