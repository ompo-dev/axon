"""Compare live Rust retrieval with the selected offline configuration.

Only raw turn snapshots enter the native process. Query text and speaker
identity arrive on stdin; evidence labels and offline rankings stay outside.
Floating point/Unicode differences may change tied rankings; measure them.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(path));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
a=load('dialogue','audit-m1-natural-dialogue.py')
ram=load('process','audit-m1-sensory-native-process.py').ram
ROOT=a.ROOT
def main():
    contextual='--contextual' in sys.argv
    out=ROOT/('native-contextual-v1' if contextual else 'native');out.mkdir(exist_ok=False)
    data=a.load('conv.json');gold=json.loads((ROOT/'multiscale-records.json').read_text(encoding='utf8'))
    lookup={(r['conversation'],r['index'],r['style']):r for r in gold}
    tissue=a.t.ROOT/'tissue.axti';assert hashlib.sha256(tissue.read_bytes()).hexdigest()=='994a6bc21f650360c1c8074503c88b1af7b09a6424d83655dd1e0f6b03920555'
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/conversation_memory_probe.exe'
    records=[];totals={};wall=[];full_parity=0
    for conv in data:
        sid=conv['sample_id']
        if sid in a.DEV:continue
        turns=a.prepare(conv['conversation']);ids={r['id'] for r in turns};snap=out/(sid+'.json')
        snap.write_text(json.dumps(dict(version=1,turns=turns),ensure_ascii=False,separators=(',',':')),encoding='utf8')
        command=[str(exe),str(tissue.resolve()),str(snap.resolve())]+(['--contextual'] if contextual else [])
        start=time.perf_counter();p=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
        times=[];n=parity=0
        try:
            assert p.stdout.readline().strip()==f'READY\t{len(turns)}';startup=(time.perf_counter()-start)*1000
            def query(s):
                p.stdin.write(s+'\n');p.stdin.flush();return p.stdout.readline().strip()
            for j,r in enumerate(conv['qa']):
                for style,(field,speaker) in a.STYLES.items():
                    ref=lookup.get((sid,j,style))
                    if ref is None:continue
                    q=(r.get(speaker) or '')+'\t'+r[field].replace('\n',' ').replace('\r',' ').replace('\t',' ')
                    t=time.perf_counter();v=query(q);ms=(time.perf_counter()-t)*1000;times.append(ms)
                    if v=='UNKNOWN':got=[]
                    else:
                        assert v.startswith('EVIDENCE\t'),v;got=v.split('\t',1)[1].split()
                    assert len(got)==len(set(got)) and set(got)<=ids
                    truth=set(ref['gold']);top=set(got[:5]);ten=set(got[:10]);n+=1;parity+=got==ref['chosen']
                    a.add(totals.setdefault(style,{}),dict(n=1,hit5=int(bool(truth&top)),all5=int(truth<=top),all10=int(truth<=ten),recall5_sum=len(truth&top)/len(truth),exact_rank=int(got==ref['chosen'])))
                    records.append(dict(conversation=sid,index=j,style=style,gold=ref['gold'],native=got,offline=ref['chosen'],ms=ms))
            assert query('\t the and')=='UNKNOWN'
            a.emit(event='native_conversation',id=sid,n=n,exact_rank=parity,turns=len(turns),snapshot_bytes=snap.stat().st_size,snapshot_sha=hashlib.sha256(snap.read_bytes()).hexdigest(),startup_ms=startup,median_ms=statistics.median(times),p95_ms=sorted(times)[int(.95*len(times))],**ram(p.pid))
            full_parity+=parity;wall+=times
        finally:
            if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
        assert p.returncode==0
    for style,v in totals.items():a.emit(event='native_style',style=style,**v)
    assert len(records)==len(gold)
    file=out/'records.json';file.write_text(json.dumps(records,separators=(',',':')),encoding='utf8')
    a.emit(event='native_total',n=len(records),exact_rank=full_parity,reference='historical_baseline' if contextual else 'offline_same_policy',median_ms=statistics.median(wall),p95_ms=sorted(wall)[int(.95*len(wall))],sha256=hashlib.sha256(file.read_bytes()).hexdigest())
if __name__=='__main__':main()
