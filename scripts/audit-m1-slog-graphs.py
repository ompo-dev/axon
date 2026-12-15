"""Fresh structural benchmark, with explicit question-node representation.

SLOG is related to COGS, not an independent natural-language domain. Train
on its official train only, choose the contraction policy on dev, and open
the password-protected generalization archive only after freezing choices.
The published password is documented in the SLOG README. Every unsupported
gold form remains in the denominator. Graph-set equality is our metric.
"""
import hashlib,importlib.util,json,statistics,time,zipfile
from collections import Counter,defaultdict
from pathlib import Path
s=importlib.util.spec_from_file_location('reduction',Path(__file__).with_name('audit-m1-cogs-reduction.py'));r=importlib.util.module_from_spec(s);s.loader.exec_module(r);a=r.a
ROOT=Path('.axon-memory/m1-slog-v1')
SHA={'train':'4cd17fc70cad89bd93304bb46bf5feae10c429680783b35c0bf57bd4d4d50c04','dev':'177128c3f64be56732a102db119139bbec33a771c485a525ea0f9f4e45926a5c','test':'b880e0b534f0b050ec43a8d7ede3e3113311561451806f6b72063f4561d3872f','generalization_sets.zip':'99a13618b033b9f5721107f4c163d035d92a2fee340b217a5a1f6abc63842647'}
base_graph=a.graph

def graph(text,lf):
    w=text.split();question='?' in lf.split()
    if question:
        if not w or w[0] not in ('Who','What'):raise ValueError('unsupported question variable')
        lf=' '.join(w[0] if x=='?' else x for x in lf.split())
    words,lex,g=base_graph(text,lf)
    if question:
        if 0 not in lex:raise ValueError('unbound question')
        lex[0]=('P','?')
    if any(not 0<=i<len(words) for i in lex):raise ValueError('position')
    return words,lex,g

def read(name):
    path=ROOT/(name if name.endswith('.zip') else name+'.tsv');b=path.read_bytes();assert hashlib.sha256(b).hexdigest()==SHA[name]
    if name.endswith('.zip'):
        with zipfile.ZipFile(path) as z:b=z.read('generalization_sets/gen_cogsLF.tsv',pwd=b'SLOG')
    return [line.split('\t') for line in b.decode().splitlines()]

def evaluate(rows,lex,bank,rules,mode,seen):
    by=defaultdict(Counter);times=[]
    for text,lf,family in rows:
        s=by[family];s['n']+=1;s['train_overlap']+=text in seen
        start=time.perf_counter_ns();p=r.predict(text,lex,bank,rules,mode);times.append((time.perf_counter_ns()-start)/1000)
        if p is not None:s['emitted']+=1
        try:words,meaning,g=graph(text,lf)
        except (ValueError,IndexError):s['unsupported_gold']+=1;continue
        if p is None:continue
        if p==g and {i:lex[w] for i,w in enumerate(words) if w in lex}==meaning:s['correct']+=1;s['fresh_correct']+=text not in seen
    return dict(n=len(rows),**{k:sum(v[k] for v in by.values()) for k in ('correct','emitted','unsupported_gold','train_overlap','fresh_correct')},median_us=statistics.median(times),families=dict(by))

def main():
    out=ROOT/'graph-campaign.json';assert not out.exists();a.graph=graph
    train=read('train');dev=read('dev');lex,data=a.acquire(train);a.LITERALS.update(w for words,l,g in data for i,w in enumerate(words) if i not in l);bank=a.fit(lex,data);rules=r.acquire(lex,data);seen={x[0] for x in train}
    configs=[('local',{}),('fallback',rules),('reduce',rules)];scores=[]
    for mode,rs in configs:
        s=dict(mode=mode,**evaluate(dev,lex,bank,rs,mode,seen));scores.append(s);print(json.dumps(dict(event='dev',**s)),flush=True)
    chosen=max(scores,key=lambda v:(v['correct'],-v['emitted']))['mode'];print('chosen',chosen,flush=True)
    results=[]
    for split,rows in [('test',read('test')),('gen',read('generalization_sets.zip'))]:
        for mode,rs in configs:
            if mode not in ('local',chosen):continue
            s=dict(split=split,mode=mode,**evaluate(rows,lex,bank,rs,mode,seen));results.append(s);print(json.dumps(dict(event='result',**s)),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(chosen=chosen,dev=scores,results=results,rules=len(rules)),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
