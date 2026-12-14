"""Native acquisition of relation proposals on SICK; HANS external transfer.

Train only on official TRAIN, choose abstention threshold only on TRIAL.
Fixed eight epochs and feature variants, no tuning on TEST or HANS.
HANS collapses neutral/contradiction to non-entailment. Labels and parse
trees are never passed to prediction. Exact input pairs overlapping train
are separately reported rather than silently dropped.
"""
import csv,hashlib,io,json,random,statistics,subprocess,time,zipfile
from pathlib import Path
from collections import Counter

ROOT=Path('.axon-memory/m1-entailment-v1')
TISSUE=Path('.axon-memory/m1-angular-digestion-v1/semantic.axsg')
EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/entailment_probe.exe'
LABELS={'ENTAILMENT':0,'NEUTRAL':1,'CONTRADICTION':2}

def emit(**r):print(json.dumps(r),flush=True)

class Process:
    def __init__(self,mode,path):
        self.p=subprocess.Popen([str(EXE),mode,str(path.resolve()),str(TISSUE.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
        assert self.p.stdout.readline().strip()=='READY',self.p.poll()
    def q(self,op,**fields):
        self.p.stdin.write(json.dumps(dict(op=op,**fields),ensure_ascii=False)+'\n');self.p.stdin.flush();s=self.p.stdout.readline();assert s,self.p.poll();return json.loads(s)
    def close(self):
        if self.p.poll() is None:self.p.stdin.write('{"op":"exit"}\n');self.p.stdin.flush();self.p.wait(timeout=10)
        assert self.p.returncode==0,self.p.stderr.read()

def load():
    b=(ROOT/'SICK.zip').read_bytes();assert hashlib.sha256(b).hexdigest()=='da272af924399fc2de4889ed55383e38822c10d16c4a949a89d597d09a0b7912'
    with zipfile.ZipFile(io.BytesIO(b)) as z:sick=list(csv.DictReader(io.StringIO(z.read('SICK.txt').decode()),delimiter='\t'))
    b=(ROOT/'hans.tsv').read_bytes();assert hashlib.sha256(b).hexdigest()=='c55b62feef9913070e88f38938dc2492018c945ac81f70139346472494124e79'
    hans=list(csv.DictReader(io.StringIO(b.decode()),delimiter='\t'));assert len(hans)==30000
    def row(r):return dict(id=r['pair_ID'],premise=r['sentence_A'],hypothesis=r['sentence_B'],label=LABELS[r['entailment_label']],group='sick',source=(r['sentence_A_original'],r['sentence_B_original']))
    def hrow(r):return dict(id=r['pairID'],premise=r['sentence1'],hypothesis=r['sentence2'],label=0 if r['gold_label']=='entailment' else 1,group=r['heuristic'],subcase=r['subcase'])
    splits={k:[row(r) for r in sick if r['SemEval_set']==k] for k in ['TRAIN','TRIAL','TEST']}
    # Entire external set, not a handpicked sample of easy transformations.
    splits['HANS']=[hrow(r) for r in hans]
    return splits

def infer(p,rows,binary=False):
    out=[]
    for r in rows:
        t=time.perf_counter_ns();v=p.q('predict',premise=r['premise'],hypothesis=r['hypothesis']);us=(time.perf_counter_ns()-t)/1000
        prop=v.get('proposal');label=None if prop is None else prop['label'];conf=None if prop is None else prop['confidence']
        if binary and prop is not None:
            # Collapse class probabilities, not just the winning class.
            q=prop['probabilities'][0];label=0 if q>=.5 else 1;conf=max(q,1-q)
        out.append(dict(id=r['id'],group=r['group'],subcase=r.get('subcase'),expected=r['label'],predicted=label,confidence=conf,us=us,correct=label==r['label']))
    return out

def stats(rows,threshold=0.):
    n=len(rows);emitted=[r for r in rows if r['confidence'] is not None and r['confidence']>=threshold];correct=sum(r['correct'] for r in emitted)
    by={str(k):dict(n=sum(r['expected']==k for r in rows),correct=sum(r['expected']==k and r['correct'] for r in emitted)) for k in sorted({r['expected'] for r in rows})}
    return dict(n=n,emitted=len(emitted),correct=correct,accuracy=correct/n,precision=correct/len(emitted) if emitted else None,coverage=len(emitted)/n,median_us=statistics.median(r['us'] for r in rows),by_label=by)

def select(rows):
    candidates=[0.]+[i/100 for i in range(34,100)]
    ok=[]
    for t in candidates:
        s=stats(rows,t)
        if s['emitted']>=20 and s['precision']>=.9:ok.append((s['emitted'],t))
    return max(ok)[1] if ok else 2.

def main():
    out=ROOT/'campaign.json';assert not out.exists();assert hashlib.sha256(TISSUE.read_bytes()).hexdigest()=='f8bd8e234e6563599db92d977179c23521251be8cba0fb93bf83c03c6b6c0487'
    d=load();train,cal,test,hans=(d[k] for k in ('TRAIN','TRIAL','TEST','HANS'))
    pair=lambda r:tuple(sorted((r['premise'].casefold(),r['hypothesis'].casefold())))
    seen={pair(r) for r in train+cal};original={tuple(sorted(r['source'])) for r in train+cal};fresh={r['id'] for r in test if pair(r) not in seen};source_fresh={r['id'] for r in test if tuple(sorted(r['source'])) not in original}
    emit(event='protocol',train=len(train),cal=len(cal),test=len(test),hans=len(hans),fresh_pairs=len(fresh),fresh_original_pairs=len(source_fresh),labels={k:dict(Counter(r['label'] for r in d[k])) for k in d})
    summaries=[];records=[]
    for mode in ('lexical','ordered','angular'):
        path=ROOT/(mode+'.axen');assert not path.exists();p=Process(mode,path);learned=refused=0;start=time.perf_counter()
        try:
            for epoch in range(8):
                rows=train.copy();random.Random(81233+epoch).shuffle(rows)
                for r in rows:
                    v=p.q('learn',premise=r['premise'],hypothesis=r['hypothesis'],label=r['label']);learned+=v.get('ok') is True;refused+='error' in v
                emit(event='epoch',mode=mode,epoch=epoch+1,learned=learned,refused=refused)
            assert p.q('save')=={'ok':True};before=infer(p,cal[:16]);fit_seconds=time.perf_counter()-start
        finally:p.close()
        p=Process(mode,path)
        try:
            calibration=infer(p,cal);assert [(r['predicted'],r['confidence']) for r in before]==[(r['predicted'],r['confidence']) for r in calibration[:16]]
            threshold=select(calibration);emit(event='calibration',mode=mode,threshold=threshold,all=stats(calibration),selective=stats(calibration,threshold))
            pred=infer(p,test);transfer=infer(p,hans,True)
        finally:p.close()
        groups={g:stats([r for r in transfer if r['group']==g]) for g in sorted({r['group'] for r in transfer})}
        subcases={g:stats([r for r in transfer if r['subcase']==g]) for g in sorted({r['subcase'] for r in transfer})}
        row=dict(mode=mode,learned=learned,refused=refused,fit_seconds=fit_seconds,bytes=path.stat().st_size,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),threshold=threshold,sick=stats(pred),fresh_pairs=stats([r for r in pred if r['id'] in fresh]),fresh_original_pairs=stats([r for r in pred if r['id'] in source_fresh]) if source_fresh else None,selective=stats(pred,threshold),hans=stats(transfer),hans_groups=groups,hans_subcases=subcases)
        emit(event='result',**{k:v for k,v in row.items() if k!='hans_subcases'});summaries.append(row);records.extend(dict(mode=mode,split='SICK',**r) for r in pred);records.extend(dict(mode=mode,split='HANS',**r) for r in transfer)
    with out.open('x',encoding='utf8') as f:json.dump(dict(summaries=summaries,records=records),f,separators=(',',':'))
    emit(event='frozen',sha256=hashlib.sha256(out.read_bytes()).hexdigest())

if __name__=='__main__':main()
