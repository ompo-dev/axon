"""Export learned structural hypotheses as bounded executable DAGs for Rust."""
import ast
import importlib.util
import json
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('law',Path(__file__).with_name('audit-m1-law-induction.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ROOT=Path('.axon-memory/m1-hypothesis-inheritance-20261214')

def compile_model(expressions,weights):
    nodes=[];index={}
    def emit(e):
        if e in index:return index[e]
        if isinstance(e,int):node={'op':'input','index':e}
        else:
            args=[emit(v) for v in e[1:]];node={'op':e[0],'a':args[0]}
            if len(args)==2:node['b']=args[1]
        i=len(nodes);nodes.append(node);index[e]=i;return i
    terms=[dict(node=emit(e),weight=float(w)) for e,w in zip(expressions,weights[1:],strict=True)]
    return dict(nodes=nodes,terms=terms,bias=float(weights[0]))

def main():
    data=json.loads((ROOT/'records.json').read_text());out=[]
    for r in data['records']:
        if r['method']!='inherited-active':continue
        e=[ast.literal_eval(v) for v in r['expression']];w=r['weights'];model=compile_model(e,w)
        x=np.random.default_rng(20261214+95000+r['seed']).uniform(-2.5,2.5,(64,4));y=m.matrix(e,x)@np.array(w)
        out.append(dict(model=model,inputs=x.tolist(),reference=y.tolist()))
    with (ROOT/'native-fixture.json').open('x') as f:json.dump(out,f,separators=(',',':'))
    print('models',len(out),'evaluations',sum(len(r['inputs']) for r in out),'max_nodes',max(len(r['model']['nodes']) for r in out))

if __name__=='__main__':main()
