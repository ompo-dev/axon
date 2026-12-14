"""Matched old/new growth probes: same policy, choices and worlds.

Five alternating executions to reduce host-time bias. Every non-timing
field must match exactly in all 24 conditions; no new accuracy claim.
"""
import hashlib,json,statistics,subprocess
from pathlib import Path
ROOT=Path('.axon-memory/m1-entailment-v1')
OLD=ROOT/'growth-before.exe'
NEW=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/structure_growth_probe.exe'

def main():
    out=ROOT/'active-efficiency.json';assert not out.exists();assert hashlib.sha256(OLD.read_bytes()).hexdigest()=='b2641ceb46ee0ff9fcd5130a600b3dba0ccbf1ac2522d30033eb89edf233a6ce'
    rows=[];ref=None
    for i in range(5):
        for mode,exe in ([('old',OLD),('new',NEW)] if i%2==0 else [('new',NEW),('old',OLD)]):
            p=subprocess.run([str(exe.resolve()),'--active-v2'],capture_output=True,encoding='utf8',timeout=30,check=True)
            rs=[json.loads(line) for line in p.stdout.splitlines()];assert len(rs)==24
            comparable=[{k:v for k,v in r.items() if k!='ms'} for r in rs]
            if ref is None:ref=comparable
            else:assert ref==comparable
            rows.extend(dict(revision=mode,run=i,**r) for r in rs)
    report=[]
    for condition in [(r['arity'],r['noise'],r['active']) for r in ref]:
        a,n,v=condition;old,new=(statistics.median(r['ms'] for r in rows if (r['arity'],r['noise'],r['active'],r['revision'])==(a,n,v,rev)) for rev in ('old','new'))
        report.append(dict(arity=a,noise=n,active=v,old_ms=old,new_ms=new,speedup=old/new))
    for r in report:print(json.dumps(r),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(parity=24*10,executables={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in [('old',OLD),('new',NEW)]},summary=report,records=rows),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
