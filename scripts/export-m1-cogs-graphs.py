"""Freeze the acquired fragment bank, with no evaluation examples in it.

Radius/majority policy was selected on dev by audit-m1-cogs-graphs.py.
Evaluation is now consumed; the native run checks implementation parity.
"""
import importlib.util,json,hashlib
from pathlib import Path
s=importlib.util.spec_from_file_location('graphs',Path(__file__).with_name('audit-m1-cogs-graphs.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT
def main():
    path=ROOT/'graphs.axcg.json';assert not path.exists()
    lex,data=a.acquire(a.load('train'));a.LITERALS.update(w for words,l,g in data for i,w in enumerate(words) if i not in l);_,local=a.fit(lex,data)
    chosen=json.loads((ROOT/'graph-campaign.json').read_bytes())['chosen'];assert chosen==['local',6,False]
    rules=[]
    for radius in range(1,7):
        for key,c in sorted(local[radius].items()):
            frag=a.choose(c,False)
            if frag is not None:rules.append([radius,key,frag])
    model=dict(version=1,lexicon=lex,literals=sorted(a.LITERALS),rules=rules)
    with path.open('x',encoding='utf8') as f:json.dump(model,f,separators=(',',':'),sort_keys=True)
    print(json.dumps(dict(bytes=path.stat().st_size,rules=len(rules),sha256=hashlib.sha256(path.read_bytes()).hexdigest())),flush=True)
if __name__=='__main__':main()
