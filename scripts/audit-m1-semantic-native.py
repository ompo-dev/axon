"""Replay the held-out linguistic frames through the native parser."""
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time
from collections import defaultdict

ROOT=Path('.axon-memory/m1-directed-digestion-20261214')
FRAME=ROOT/'semantic-frames-clean'
REL=ROOT/'conditional'
TISSUE=Path('.axon-memory/m1-relational-tissue-20261214/tissue.axti')
def main():
    records=json.loads((FRAME/'records.json').read_text(encoding='utf8'))
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/conditional_relation_probe.exe'
    p=subprocess.Popen([str(exe),str(TISSUE.resolve()),str((REL/'programs.json').resolve()),str((FRAME/'program.json').resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
    try:
        assert p.stdout.readline().strip()=='READY'
        def q(mode,text):
            p.stdin.write(mode+'\t'+text.replace('\n',' ').replace('\r',' ').replace('\t',' ')+'\n')
            p.stdin.flush()
            return p.stdout.readline().strip()
        emitted=correct=parity=0;times=[];by_pair=defaultdict(list)
        for r in records:
            start=time.perf_counter();v=q('FRAME',r['text']);times.append((time.perf_counter()-start)*1000)
            got=v.split('\t')[1:] if v.startswith('FRAME\t') else None
            emitted+=got is not None;correct+=got==r['expected'];parity+=got==r['answer']
            by_pair[tuple(r['expected'])].append(r['text'])
        print(json.dumps(dict(event='frame',n=len(records),emitted=emitted,correct=correct,parity=parity,median_ms=statistics.median(times))),flush=True)
        assert q('FRAME','No marker here.')=='UNKNOWN'
        rel=json.loads((REL/'native/records.json').read_text(encoding='utf8'))
        n=parsed=proposed=top1=top5=0
        for r in rel:
            key=(r['predicate'],r['subject'])
            if key not in by_pair:continue
            prompt=min(by_pair[key]);v=q('ASK',prompt);n+=1
            f=q('FRAME',prompt);valid=f=='FRAME\t'+key[0]+'\t'+key[1];parsed+=valid
            got=v.split('\t') if v.startswith('PROPOSALS\t') else None
            proposed+=got is not None
            if valid and got:
                candidate=got[3].split();assert candidate==r['native_selected']
                top1+=candidate[0] in r['gold'];top5+=bool(set(candidate)&set(r['gold']))
        print(json.dumps(dict(event='composed',n=n,parsed=parsed,proposed=proposed,top1=top1,top5=top5)),flush=True)
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=10)
    assert p.returncode==0
if __name__=='__main__':main()
