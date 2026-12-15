"""Test whether digested semantic memberships transfer learned event frames.

Leave a literal variant out of all event patterns. Only positions already
showing variation in the remaining patterns may accept a replacement.
Score lexical vs digested semantic matching on consumed bAbI test data.
The validation set selects a threshold; corrupted clauses are a synthetic
rejection control, not natural negative semantics.
"""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import random
import sys
import time

def module(name,path):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(path));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
g=module('grammar','audit-m1-event-grammar.py');t=module('tissue','audit-m1-relational-tissue.py')
ROOT=g.ROOT

def masks(patterns):
    groups=defaultdict(set)
    for p in patterns:
        for i,v in enumerate(p):
            if v in ('@entity','@value'):continue
            groups[(tuple(p[:i])+('@lex',)+tuple(p[i+1:]),i)].add(v)
    return {k:v for k,v in groups.items() if len(v)>=2}

class Transfer(g.Session):
    def __init__(self,m,mode,threshold,sim):
        super().__init__(m,'last-write');self.mode=mode;self.threshold=threshold;self.sim=sim
        self.variants=[(k,v,explicit) for explicit,name in [(True,'explicit'),(False,'implicit')] for k,v in masks(m[name]).items()]
    def observe(self,s):
        # Exact matches always take precedence. Restore focus for the
        # uncertain alternative, but never modify state on a rejected one.
        focus=self.focus
        if super().observe(s):return True
        if self.mode=='strict':return False
        w=g.words(s);possible=set()
        for (p,i),alts,explicit in self.variants:
            if len(w)!=len(p):continue
            m=g.match(tuple(w[i] if v=='@lex' else v for v in p),w)
            if m is None or not explicit and focus is None:continue
            score=max(self.sim(self.mode,w[i],v) for v in alts)
            if score<self.threshold:continue
            possible.add((m.get('@entity',focus),m['@value'],explicit))
        if len(possible)!=1:return False
        key,value,explicit=next(iter(possible));self.state[key]=value;self.focus=key if explicit else focus
        return True

def main():
    start=time.perf_counter();model=json.loads((ROOT/'grammar.json').read_text());words,mem=t.restore();ids={w:i for i,w in enumerate(words)}
    # Derive candidate holdouts from the largest observed variation group in
    # explicit frames; the learner is not given a movement-verb dictionary.
    holdouts=sorted(max(masks(model['explicit']).values(),key=lambda s:(len(s),sorted(s))))
    val=g.load('coref-validation');test=g.load('coref-test')
    def sim(mode,a,b):
        if a==b:return 1.
        if mode=='blind':return 1.
        if mode=='spelling':
            f=lambda s:{('^'+s.casefold()+'$')[i:i+3] for i in range(len(s))}
            x,y=f(a),f(b);return len(x&y)/max(1,len(x|y))
        a,b=a.casefold(),b.casefold()
        if a not in ids or b not in ids:return 0.
        x,y=set(mem[ids[a]]),set(mem[ids[b]]);return len(x&y)/len(x|y)
    totals=defaultdict(int)
    for held in holdouts:
        m={**model,'explicit':[p for p in model['explicit'] if held not in p],'implicit':[p for p in model['implicit'] if held not in p]}
        def relevant(rows):return [r for r in rows if any(held in g.words(s) for s in r['passage'].splitlines())]
        vset=relevant(val);tset=relevant(test)
        # Generate negative clauses in exactly the withheld slot. Exclude
        # all grammar literals from the random vocabulary pool.
        literals={v.casefold() for name in ('explicit','implicit') for p in model[name] for v in p}
        rng=random.Random(20261214);pool=[x for x in words if x not in literals and x.isalpha() and len(x)>=3]
        negatives=[]
        for r in vset[:40]:
            lines=r['passage'].splitlines()
            for j,s in enumerate(lines):
                if held in g.words(s):
                    negatives.append((lines[:j],' '.join(rng.choice(pool) if v==held else v for v in g.words(s))));break
        def evaluate(mode,th,rows):
            count=0
            for r in rows:
                sess=Transfer(m,mode,th,sim)
                for s in r['passage'].splitlines():sess.observe(s)
                count+=sess.ask(r['question'])==r['answer']
            return count
        def false_accept(mode,th):
            n=0
            for prefix,s in negatives:
                sess=Transfer(m,mode,th,sim)
                for line in prefix:sess.observe(line)
                n+=sess.observe(s)
            return n
        for mode in ('strict','blind','spelling','semantic'):
            grid=[.01,.03,.05,.1,.15,.2,.3,.5,1.01] if mode in ('spelling','semantic') else [.5]
            choices=[(evaluate(mode,z,vset),false_accept(mode,z),z) for z in grid]
            # Select maximum validation accuracy among thresholds with <=10%
            # false synthetic admissions. If impossible use strictest score.
            eligible=[x for x in choices if x[1]<=len(negatives)//10]
            vc,fa,th=max(eligible or choices,key=lambda x:(x[0],-x[1],x[2]))
            correct=evaluate(mode,th,tset);totals[mode]+=correct
            g.emit(event='holdout',literal=held,method=mode,validation=len(vset),validation_correct=vc,negative=len(negatives),false_accept=fa,threshold=th,test=len(tset),correct=correct)
        totals['test']+=len(tset)
    g.emit(event='summary',**totals,seconds=time.perf_counter()-start)
if __name__=='__main__':main()
