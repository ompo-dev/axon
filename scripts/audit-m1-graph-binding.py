"""End-to-end text -> graph -> evidence-bound answer diagnostic.

Generate questions from existing held-out SLOG statements using their gold
forms only to construct inputs and expected answers. No gold graph enters
native inference. Negative controls replace a retained proper name, so the
entire event structure cannot match. This is a synthetic diagnostic on
consumed material, not a natural dialogue benchmark or fresh reserve.
"""
import hashlib,importlib.util,json,random,statistics,subprocess,time
from pathlib import Path
from collections import Counter
s=importlib.util.spec_from_file_location('gap',Path(__file__).with_name('audit-m1-slog-gap.py'));g=importlib.util.module_from_spec(s);s.loader.exec_module(g)
ROOT=g.ROOT;EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/semantic_graph_probe.exe'

def cases(rows,lex):
    names=sorted(w for w,(k,v) in lex.items() if k=='P' and v!='?')
    seen=set();out=[]
    for text,lf,family in rows:
        words,l,edges=g.e.b.graph(text,lf)
        if words[-1]!='.' or any(w in ('was','were','did','?') for w in words):continue
        verbs=sorted(i for i,(k,_) in l.items() if k=='V')
        if not verbs:continue
        first=verbs[0];targets=sorted({y for x,r,y in edges if x in verbs and r in ('theme','recipient') and y>first and l[y][0] in ('P','N')})
        for target in targets:
            if sum(y==target for _,_,y in edges)!=1 or any(x==target and y>=0 for x,_,y in edges):continue
            kind,lemma=l[target];removed={target}
            if kind=='N':
                if target<1 or words[target-1] not in ('a','the'):continue
                removed.add(target-1)
            retained=[i for i,(k,_) in l.items() if k=='P' and i not in removed]
            if not retained:continue
            body=[l[first][1] if i==first else w for i,w in enumerate(words[:-1]) if i not in removed]
            if body[0] in ('A','The'):body[0]=body[0].lower()
            question=' '.join(['Who' if kind=='P' else 'What','did',*body,'?'])
            key=(text,question)
            if key in seen:continue
            seen.add(key)
            altered=words.copy();changed=retained[0];altered[changed]=next(w for w in names if w not in words)
            out.append(dict(statement=text,question=question,expected=lemma,position=target,negative=' '.join(altered),family=family,kind=kind,role=next(r for x,r,y in edges if y==target)))
    # Fixed shuffle, no selection on native predictions.
    random.Random(981733).shuffle(out);return out[:2048]

def main():
    out=ROOT/'graph-binding-v1.json';assert not out.exists();model=ROOT/'graphs-v4.axcg.json';assert hashlib.sha256(model.read_bytes()).hexdigest()=='8279368694236b35c609e3ebcc175a2a36212578455759827eb42abc504aab37'
    lex,_,_,_=g.e.acquire();rows=cases(g.e.b.read('test'),lex);assert rows
    p=subprocess.Popen([str(EXE),str(model.resolve()),'--bind'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
    records=[];times=[];counts=Counter()
    def ask(statement,question):
        t=time.perf_counter_ns();p.stdin.write(json.dumps(dict(statement=statement,question=question))+'\n');p.stdin.flush();s=p.stdout.readline();times.append((time.perf_counter_ns()-t)/1000);assert s,p.poll();return json.loads(s)
    try:
        assert p.stdout.readline().strip()=='READY'
        for r in rows:
            pos=ask(r['statement'],r['question']);neg=ask(r['negative'],r['question']);ok=pos is not None and pos['lemma']==r['expected'] and pos['position']==r['position'];counts['correct']+=ok;counts['wrong']+=pos is not None and not ok;counts['unknown']+=pos is None;counts['negative_refused']+=neg is None;counts['negative_emitted']+=neg is not None;records.append(dict(**r,answer=pos,negative_answer=neg,correct=ok))
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
        assert p.returncode==0,p.stderr.read()
    summary=dict(pairs=len(rows),queries=2*len(rows),**counts,median_us=statistics.median(times),by_kind=dict(Counter(r['kind'] for r in rows)),by_role=dict(Counter(r['role'] for r in rows)))
    with out.open('x',encoding='utf8') as f:json.dump(dict(summary=summary,records=records),f,separators=(',',':'))
    print(json.dumps(summary),flush=True);print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
