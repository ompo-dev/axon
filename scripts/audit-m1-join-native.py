"""Native parity, full set scoring and generalization to renamed entities."""
import importlib.util
import json
import pathlib
import random
import re
import statistics
import subprocess
import time
spec=importlib.util.spec_from_file_location('join',pathlib.Path(__file__).with_name('audit-m1-inductive-joins.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
g=a.g;root=g.ROOT/'inductive-joins-v2'
def main():
    exe=pathlib.Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/inductive_join_probe.exe'
    all_records=[]
    for k in a.FILES:
        model=root/(k+'.json');m=json.loads(model.read_text());fit=g.load(k+'-train');val=g.load(k+'-validation');seen={(r['passage'],r['question']) for r in fit+val}
        rows=[r for r in g.load(k+'-test') if (r['passage'],r['question']) not in seen]
        p=subprocess.Popen([str(exe),str(model.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
        exact=covered=parity=0;times=[];renamed=0
        try:
            assert p.stdout.readline().strip()=='READY'
            def q(s):p.stdin.write(s+'\n');p.stdin.flush();return p.stdout.readline().strip()
            def run(r):
                assert q('/reset')=='RESET';t=time.perf_counter()
                for s in r['passage'].splitlines():assert q('OBS\t'+s)=='OK',s
                v=q('ASK\t'+r['question']);return (v.split('\t')[1].split() if v.startswith('CANDIDATES\t') else []),(time.perf_counter()-t)*1000
            for i,r in enumerate(rows):
                v,ms=run(r);times.append(ms);ref=a.interpret(m,r);assert v==ref,(k,r,v,ref);parity+=1
                exact+=v==[r['answer'].casefold()];covered+=r['answer'].casefold() in v
                # Rename only open entity slots, not learned relation words
                # or lexical alignments. Renamed cases are correlated.
                fs=a.facts(r,m)
                entities={x[j] for x in fs[0] for j in (0,2)} if k=='binary' else {x[0] for f in fs for x in f if x[0] not in m['align']}
                if k=='deduction':entities={x[0] for x in fs[m['rules'][0][1]]}
                mapping={x:f'z{i}q{j}x' for j,x in enumerate(sorted(entities))}
                replace=lambda s:re.sub(r'\b\w+\b',lambda x:mapping.get(x[0].casefold(),x[0]),s)
                z={**r,'passage':replace(r['passage']),'question':replace(r['question'])}
                zz,_=run(z);expected=sorted(mapping.get(x,x) for x in ref);assert zz==expected,(k,z,zz,expected);renamed+=1
                all_records.append(dict(kind=k,question=r['question'],expected=r['answer'],candidates=v))
            print(json.dumps(dict(kind=k,n=len(rows),exact=exact,covered=covered,parity=parity,renamed_parity=renamed,median_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*len(times))])),flush=True)
        finally:
            if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
        assert p.returncode==0
    with (root/'native-records.json').open('x',encoding='utf-8') as f:json.dump(all_records,f,separators=(',',':'))
if __name__=='__main__':main()
