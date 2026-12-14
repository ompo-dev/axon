"""Matched executable comparison. No answer labels enter either process.

The original evaluation conversations are already consumed. Exact ranking
parity, not a fresh accuracy claim, is the acceptance condition here.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import time

spec = importlib.util.spec_from_file_location('native', Path(__file__).with_name('audit-m1-natural-memory-native.py'))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def main():
    root = a.ROOT
    old = root/'conversation-memory-9bb12b5.exe'
    new = Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/conversation_memory_probe.exe'
    assert hashlib.sha256(old.read_bytes()).hexdigest() == '777353eb213cb43f11726af093057b35e106f45895d5989b81ff4744e1c00bad'
    tissue = a.a.t.ROOT/'tissue.axti'
    assert hashlib.sha256(tissue.read_bytes()).hexdigest() == '994a6bc21f650360c1c8074503c88b1af7b09a6424d83655dd1e0f6b03920555'
    out = root/'memory-efficiency-v1.json'
    assert not out.exists()
    data = a.a.load('conv.json')
    records = []
    for mode in ('baseline', 'contextual'):
        hist = json.loads((root/('native-contextual-v1' if mode=='contextual' else 'native')/'records.json').read_text(encoding='utf8'))
        expected = {(r['conversation'],r['index'],r['style']): r['native'] for r in hist}
        for i,c in enumerate(data):
            sid = c['sample_id']
            if sid in a.a.DEV: continue
            snap = root/'native'/(sid+'.json')
            rows = [(j,style,(r.get(speaker) or '')+'\t'+r[field].replace('\n',' ').replace('\r',' ').replace('\t',' ')) for j,r in enumerate(c['qa']) for style,(field,speaker) in a.a.STYLES.items() if (sid,j,style) in expected]
            for rev,exe in ([('old',old),('new',new)] if i%2==0 else [('new',new),('old',old)]):
                start = time.perf_counter()
                p = subprocess.Popen([str(exe),str(tissue.resolve()),str(snap.resolve())]+(['--contextual'] if mode=='contextual' else []),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
                times=[];parity=0
                try:
                    assert p.stdout.readline().startswith('READY\t')
                    startup = (time.perf_counter()-start)*1000
                    for j,style,q in rows:
                        t=time.perf_counter_ns();p.stdin.write(q+'\n');p.stdin.flush();v=p.stdout.readline().strip();times.append((time.perf_counter_ns()-t)/1000)
                        got=[] if v=='UNKNOWN' else v.removeprefix('EVIDENCE\t').split()
                        parity+=got==expected[sid,j,style]
                    row=dict(mode=mode,revision=rev,conversation=sid,n=len(rows),parity=parity,startup_ms=startup,latencies_us=times,**a.ram(p.pid))
                    records.append(row)
                    print(json.dumps({k:v for k,v in row.items() if k!='latencies_us'}|{'median_us':statistics.median(times)}),flush=True)
                finally:
                    if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
                assert p.returncode==0
    summary=[]
    for mode in ('baseline','contextual'):
        for rev in ('old','new'):
            rs=[r for r in records if (r['mode'],r['revision'])==(mode,rev)]
            ts=sorted(t for r in rs for t in r['latencies_us'])
            row=dict(mode=mode,revision=rev,n=sum(r['n'] for r in rs),parity=sum(r['parity'] for r in rs),median_us=statistics.median(ts),p95_us=ts[int(.95*len(ts))],max_ws=max(r['working_set_bytes'] for r in rs),peak_ws=max(r['peak_working_set_bytes'] for r in rs),median_startup_ms=statistics.median(r['startup_ms'] for r in rs))
            print(json.dumps(row),flush=True);summary.append(row)
    with out.open('x',encoding='utf8') as f:json.dump(dict(executables={r:hashlib.sha256(p.read_bytes()).hexdigest() for r,p in [('old',old),('new',new)]},summary=summary,records=records),f,separators=(',',':'))
    assert all(r['n']==r['parity']==4208 for r in summary)


if __name__=='__main__':main()
