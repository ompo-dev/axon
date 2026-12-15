"""Freeze SLOG v3 from its training set only, after diagnostic policy selection."""
import hashlib,importlib.util,json
from pathlib import Path
s=importlib.util.spec_from_file_location('subgraphs',Path(__file__).with_name('audit-m1-slog-subgraphs.py'));v=importlib.util.module_from_spec(s);s.loader.exec_module(v);a=v.a;b=v.b;r=v.r;ROOT=v.ROOT

def acquire():
    a.graph=b.graph
    lex,data=a.acquire(b.read('train'));a.LITERALS.update(w for words,l,g in data for i,w in enumerate(words) if i not in l);bank=a.fit(lex,data);pp=r.acquire(lex,data);rc=v.acquire(lex,data)
    return lex,bank,pp,rc

def main():
    out=ROOT/'graphs-v3.axcg.json';assert not out.exists();assert json.loads((ROOT/'subgraphs-v3.json').read_bytes())['chosen']=='reduce'
    lex,bank,pp,rc=acquire();rules=[]
    for radius in range(1,7):
        for key,c in sorted(bank[1][radius].items()):
            frag=a.choose(c,False)
            if frag is not None:rules.append([radius,key,frag])
    model=dict(version=3,lexicon=lex,literals=sorted(a.LITERALS),rules=rules,contractions=[[p,x] for p,x in sorted(pp.items())],subgraphs=[[p,x] for p,x in sorted(rc.items())])
    with out.open('x',encoding='utf8') as f:json.dump(model,f,separators=(',',':'),sort_keys=True)
    print(json.dumps(dict(bytes=out.stat().st_size,rules=len(rules),sha256=hashlib.sha256(out.read_bytes()).hexdigest())),flush=True)
if __name__=='__main__':main()
