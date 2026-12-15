"""Learn executable string-to-action compositions from SCAN demonstrations.

No command-specific grammar, pretrained weights or next-token objective.
The inductive bias is literal string boundaries, substitution, concatenation
and reversal. This is supervised program induction, not general conversation.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

ROOT=Path('.axon-memory/m1-compositional-language-20261214')
REV='c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f'
FILES={'jump':('add_prim_split/tasks_train_addprim_jump.txt','add_prim_split/tasks_test_addprim_jump.txt'),'length':('length_split/tasks_train_length.txt','length_split/tasks_test_length.txt')}
HASHES={
    'tasks_train_addprim_jump.txt':'e3c78485692e028eed4205e1b8b3fd0e785ef2c12d45b5b89204dadf5b239e23',
    'tasks_test_addprim_jump.txt':'8147ae2651422c701162e174d9d66158daa57858a26b30317ac61797118ac7a5',
    'tasks_train_length.txt':'b034212dc7cf87ce62f3a067dd6ad49c4d5cd18d51d615d13825516bcb1ebbc2',
    'tasks_test_length.txt':'0760752ed34a75116ae11dcc1ee17526b7500060da1366540730fa24894d7db3',
    'tasks_train_addprim_turn_left.txt':'1b3fed86055dd7689d217f1b90cc8960aeb1cf200f4f209dc47935761b05304c',
    'tasks_test_addprim_turn_left.txt':'15a82c2d25ac7c3c1fff7e18051fb085974ef3617de895c520d02144396a10e2',
    'tasks_train_template_jump_around_right.txt':'f63ba9149feeb021fbb44132265d7b15e6a07e6b12c9d3220418d97d97d71735',
    'tasks_test_template_jump_around_right.txt':'a3a27e06adece97da26ae506de08c4b6848035970c561691edbf4dcb1e45f9af',
    'tasks_train_template_around_right.txt':'d5d35d174d557645fc61f289424afa0d95fde21422c59a9819e2d0fcfa9d419f',
    'tasks_test_template_around_right.txt':'fc78a5d1077dc2c206d6c42ed89fb9022867618c3f331179bafd3ec1ca699474',
    'tasks_train_template_opposite_right.txt':'b4fe224a2dd636952a90b7e5552017620ab07e0c465db0ee2dddfb0f727feeb6',
    'tasks_test_template_opposite_right.txt':'e7fc129633f82decd39248517a8945385b77009f721f9f4f58df213f73a29a47',
    'tasks_train_template_right.txt':'a09e125dc95c59843d087fd50852c57bc4e77997e2cd69aa04a9a934eea9089b',
    'tasks_test_template_right.txt':'506bed814f8a6ec1eef9c226eb9b2055bc984925902a94d020a23a41080993bb',
}

def load(name):
    path=ROOT/Path(name).name
    if not path.exists():
        with urlopen(f'https://raw.githubusercontent.com/brendenlake/SCAN/{REV}/{name}',timeout=60) as r:data=r.read(8_000_001)
        assert len(data)<=8_000_000 and hashlib.sha256(data).hexdigest()==HASHES[path.name]
        with path.open('xb') as f:f.write(data)
    data=path.read_bytes();digest=hashlib.sha256(data).hexdigest();assert digest==HASHES[path.name];print(json.dumps(dict(event='source',path=name,bytes=len(data),sha256=digest)),flush=True)
    out={}
    for row in data.decode().splitlines():
        a,b=row.split(' OUT: ');a=a.removeprefix('IN: ').strip();b=tuple(b.split());assert a not in out or out[a]==b;out[a]=b
    return out

def template(x,y):
    # Replace nonoverlapping occurrences of an observed operand with a slot.
    if not x:return None
    result=[];i=0;count=0
    while i<len(y):
        if y[i:i+len(x)]==x:result.append(None);i+=len(x);count+=1
        else:result.append(y[i]);i+=1
    return tuple(result) if count else None

def substitute(pattern,x):return tuple(v for a in pattern for v in (x if a is None else (a,)))

class Learner:
    def __init__(self,train,factored=False,scoped=False,analogical=False):
        self.scoped=scoped
        self.atoms={};self.unary={};self.binary={};total=Counter();votes=defaultdict(Counter);examples=defaultdict(set);btotal=Counter();bv=defaultdict(Counter)
        for s,y in train.items():
            spaces=[i for i,c in enumerate(s) if c==' ']
            for i in spaces:
                for side,x,affix in [('suffix',s[:i],s[i:]),('prefix',s[i+1:],s[:i+1])]:
                    if affix.strip().count(' ')>1 or x not in train:continue
                    key=(side,affix);total[key]+=1;t=template(train[x],y)
                    if t is not None:votes[key][t]+=1;examples[key,t].add(train[x])
            for i,j in zip(spaces,spaces[1:]):
                a,b=s[:i],s[j+1:];key=s[i:j+1]
                if a not in train or b not in train:continue
                btotal[key]+=1;u,v=train[a],train[b]
                if u+v==y:bv[key]['forward']+=1
                if v+u==y:bv[key]['reverse']+=1
        for key,c in votes.items():
            t,n=c.most_common(1)[0]
            if n>=3 and n==total[key] and len(examples[key,t])>=2:self.unary[key]=t
        for key,c in bv.items():
            op,n=c.most_common(1)[0]
            if n>=3 and n==btotal[key]:self.binary[key]=op
        if factored:
            # Re-induce transformations only within components, after the
            # connective operators are discovered. Do not hand-code words.
            local={s:y for s,y in train.items() if not any(k in s for k in self.binary)}
            total=Counter();votes=defaultdict(Counter);examples=defaultdict(set)
            for s,y in local.items():
                for i,c in enumerate(s):
                    if c!=' ':continue
                    for side,x,affix in [('suffix',s[:i],s[i:]),('prefix',s[i+1:],s[:i+1])]:
                        if affix.strip().count(' ')>1 or x not in local:continue
                        key=(side,affix);total[key]+=1;t=template(local[x],y)
                        if t is not None:votes[key][t]+=1;examples[key,t].add(local[x])
            self.unary={}
            for key,c in votes.items():
                t,n=c.most_common(1)[0]
                if n>=3 and n==total[key] and len(examples[key,t])>=2:self.unary[key]=t
        # Eliminate literal affixes containing an already learned binary separator.
        self.unary={k:v for k,v in self.unary.items() if not any(a.strip() in k[1].strip().split() for a in self.binary)}
        for s,y in sorted(train.items(),key=lambda v:(len(v[0]),v[0])):
            if self.parse(s)!=y:self.atoms[s]=y;self.parse.cache_clear()
        self.parse.cache_clear()
        if analogical:
            # Learn an equivalence between changing an input ending and
            # replacing an action constant. Require at least two distinct
            # operator families witnessing the same substitution.
            evidence=defaultdict(set)
            items=list(self.unary.items())
            for (side,a),u in items:
                for (other,b),v in items:
                    if side!=other or side!='suffix' or len(u)!=len(v):continue
                    prefix,_,tail=a.rpartition(' ');prefix2,_,tail2=b.rpartition(' ')
                    if prefix!=prefix2 or tail==tail2:continue
                    differences={(x,y) for x,y in zip(u,v) if x!=y}
                    if len(differences)!=1:continue
                    x,y=next(iter(differences))
                    if x is None or y is None or tuple(y if c==x else c for c in u)!=v:continue
                    evidence[tail,tail2,x,y].add(prefix)
            learned=[k for k,v in evidence.items() if len(v)>=2];proposals=defaultdict(set)
            for a,b,x,y in learned:
                for (side,s),pattern in items:
                    prefix,sep,tail=s.rpartition(' ')
                    if side=='suffix' and tail==a and x in pattern:
                        key=(side,prefix+sep+b);proposals[key].add(tuple(y if z==x else z for z in pattern))
            old_atoms=dict(self.atoms);old_rules=dict(self.unary)
            for k,v in proposals.items():
                if k not in self.unary and len(v)==1:self.unary[k]=next(iter(v))
            atom_proposals=defaultdict(set)
            for a,b,x,y in learned:
                for s,p in old_atoms.items():
                    prefix,sep,tail=s.rpartition(' ')
                    if sep and tail==a and x in p and not any(k in s for k in self.binary):
                        atom_proposals[prefix+sep+b].add(tuple(y if z==x else z for z in p))
            for k,v in atom_proposals.items():
                if k not in self.atoms and k not in train and len(v)==1:self.atoms[k]=next(iter(v))
            self.parse.cache_clear()
            if any(self.parse(s)!=y for s,y in train.items()):self.atoms=old_atoms;self.unary=old_rules;self.parse.cache_clear()

    @lru_cache(maxsize=65536)
    def parse(self,s):
        if s in self.atoms:return self.atoms[s]
        candidates=set()
        for (side,affix),t in (() if self.scoped and any(k in s for k in self.binary) else self.unary.items()):
            if side=='suffix' and s.endswith(affix):child=s[:-len(affix)]
            elif side=='prefix' and s.startswith(affix):child=s[len(affix):]
            else:continue
            if child and (a:=self.parse(child)) is not None:candidates.add(substitute(t,a))
        for sep,op in self.binary.items():
            i=s.find(sep)
            while i>=0:
                a,b=self.parse(s[:i]),self.parse(s[i+len(sep):]);i=s.find(sep,i+1)
                if a is not None and b is not None:candidates.add(a+b if op=='forward' else b+a)
        if len(candidates)==1:return next(iter(candidates))
        return None

    def state(self):return dict(atoms=self.atoms,unary=[[s,a,t] for (s,a),t in self.unary.items()],binary=self.binary,scoped=self.scoped)

def main():
    ROOT.mkdir(exist_ok=True)
    analogical='--analogical' in sys.argv;scoped='--scoped' in sys.argv or analogical;factored='--factored' in sys.argv or scoped
    splits=FILES if '--fresh' not in sys.argv else {name:(f'{directory}/tasks_train_{stem}.txt',f'{directory}/tasks_test_{stem}.txt') for name,directory,stem in [('turn_left','add_prim_split','addprim_turn_left'),('jump_around_right','template_split','template_jump_around_right'),('around_right','template_split','template_around_right')]}
    if '--transfer' in sys.argv:splits={name:(f'template_split/tasks_train_template_{name}.txt',f'template_split/tasks_test_template_{name}.txt') for name in ('around_right','opposite_right','right')}
    for name,paths in splits.items():
        train=load(paths[0]);start=time.perf_counter();m=Learner(train,factored,scoped,analogical);elapsed=time.perf_counter()-start;payload=json.dumps(m.state(),separators=(',',':')).encode()
        with (ROOT/f'{name}-model{"-analogical" if analogical else "-scoped" if scoped else "-factored" if factored else ""}.json').open('xb') as f:f.write(payload)
        # Freeze the learned model before opening the test split.
        train_ok=sum(m.parse(s)==y for s,y in train.items());m.parse.cache_clear();test=load(paths[1]);assert not set(train)&set(test)
        ok=accepted=0;times=[];bad=[]
        for s,y in test.items():
            t=time.perf_counter();a=m.parse(s);times.append(time.perf_counter()-t);ok+=int(a==y);accepted+=int(a is not None)
            if a!=y and len(bad)<10:bad.append([s,y,a])
        print(json.dumps(dict(event='result',split=name,train=len(train),train_correct=train_ok,test=len(test),correct=ok,accepted=accepted,atoms=len(m.atoms),unary=len(m.unary),binary=len(m.binary),bytes=len(payload),fit_seconds=elapsed,median_us=sorted(times)[len(times)//2]*1e6,errors=bad,operators=m.state()['unary'],composition=m.binary)),flush=True)
        m.parse.cache_clear()

if __name__=='__main__':main()
