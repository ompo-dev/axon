"""Export v4 gap binding with verb frames from official train only."""
import importlib.util,json,hashlib
from pathlib import Path
s=importlib.util.spec_from_file_location('gap',Path(__file__).with_name('audit-m1-slog-gap.py'));g=importlib.util.module_from_spec(s);s.loader.exec_module(g);ROOT=g.ROOT

def main():
    out=ROOT/'graphs-v4.axcg.json';assert not out.exists();source=ROOT/'graphs-v3.axcg.json';assert hashlib.sha256(source.read_bytes()).hexdigest()=='1aebb9b970b3b44cdab80945ef2c006d72f7480c9a70679329019813bf83aa17'
    assert json.loads((ROOT/'gap-v4-nominal.json').read_bytes())['chosen']=='nominal'
    model=json.loads(source.read_bytes());g.e.a.graph=g.e.b.graph;lex,data=g.e.a.acquire(g.e.b.read('train'));frames,_=g.acquire(lex,data)
    assert {k:tuple(v) for k,v in model['lexicon'].items()}==lex
    model['version']=4;model['gap_frames']={k:sorted(r for r in c if len(set(r))==len(r)) for k,c in frames.items()};model['gap_carrier']=next(w for w,(k,_) in sorted(lex.items()) if k=='N' and w.islower())
    with out.open('x',encoding='utf8') as f:json.dump(model,f,separators=(',',':'),sort_keys=True)
    print(json.dumps(dict(bytes=out.stat().st_size,verbs=len(frames),frames=sum(map(len,model['gap_frames'].values())),carrier=model['gap_carrier'],sha256=hashlib.sha256(out.read_bytes()).hexdigest())),flush=True)
if __name__=='__main__':main()
