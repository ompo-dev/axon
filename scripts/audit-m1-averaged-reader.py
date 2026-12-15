"""Matched reader training, frozen weights and external English SQuAD2.
CoQA is a consumed training/calibration source. Exclude shared Portuguese
SQuAD article titles and all exact normalized CoQA passages in evaluation.
No teacher at inference; no claim of dialogue or full semantic equivalence.
"""
import hashlib,importlib.util,json,random,statistics,subprocess,sys,time,urllib.request
from pathlib import Path
s=importlib.util.spec_from_file_location('frontier',Path(__file__).with_name('audit-m1-reader-frontier.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
SOURCE=Path.home()/'.devspace/worktrees/axon-8ea878ea';ROOT=Path('.axon-memory/m1-averaged-reader-v1');REV='eee5fdbf62f8613a7812b03419e6b29617b74fd1';BLOB='c6fa1a89a12c90b7fbfa8f6fb437cfff27af41ca';SEED=873112
def emit(**v):print(json.dumps(v),flush=True)
def select(rows,n):return sorted(rows,key=lambda r:hashlib.sha256(f"{SEED}:{r['story']}:{r['turn']}".encode()).digest())[:n]
def fit(mode,rows):
    path=ROOT/(mode+'.axsr');p=a.coqa.Process.__new__(a.coqa.Process);p.p=subprocess.Popen([str(a.coqa.EXE),str(path.resolve()),'--'+mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1);assert p.p.stdout.readline().strip()=='READY';start=time.perf_counter();learned=0;unsupported=0
    try:
        for epoch in range(3):
            order=rows.copy();random.Random(SEED+epoch).shuffle(order)
            for r in order:
                answer=r['answer'];label=a.coqa.norm(answer)
                if label in (['yes'],['no']):continue
                v=p.q('learn',question=r['question'],history=r['history'],text=r['text'],answer=None if label==['unknown'] else answer);learned+=v.get('learned') is True;unsupported+=v.get('learned') is not True
        assert p.q('save')=={'ok':True}
    finally:p.close()
    return dict(sha256=a.digest(path),bytes=path.stat().st_size,learned=learned,unsupported=unsupported,seconds=time.perf_counter()-start)
def infer(path,rows):
    p=a.coqa.Process(path);out=[]
    try:
        for r in rows:
            t=time.perf_counter_ns();v=p.q('read',question=r['question'],history=r['history'],text=r['text']);us=(time.perf_counter_ns()-t)/1000;prop=v.get('proposal');
            if prop:assert r['text'].encode()[prop['start']:prop['end']].decode()==prop['text']
            out.append(dict(row=r,prop=prop,us=us))
    finally:p.close()
    return out
def scored(mode,split,rows,threshold):
    return [a.scored(mode,split,r['row'],r['prop']['text'] if r['prop'] and r['prop']['margin']>threshold else 'unknown',r['us']) for r in rows]
def main():
    ROOT.mkdir();a.coqa.ROOT=SOURCE/'.axon-memory/m1-coqa-reader-v1';sys.path.insert(0,str(SOURCE/'.axon-memory/m1-grounded-language-20261211/arrow-cpu'));train0,dev0=a.coqa.load('train'),a.coqa.load('validation');dev=a.coqa.unique(dev0);dev_keys={a.coqa.key(r) for r in dev};train=[r for r in a.coqa.unique(train0) if a.coqa.key(r) not in dev_keys];fit_rows=select(list(a.coqa.questions(train[:256])),2048);cal=select(list(a.coqa.questions(train[256:320])),512)
    manifest=dict(seed=SEED,fit=len(fit_rows),calibration=len(cal),revision=REV,blob=BLOB,source='https://github.com/rajpurkar/SQuAD-explorer',models={});emit(event='protocol',fit=len(fit_rows),cal=len(cal),revision=REV)
    for mode in ('anchored','averaged'):
        model=fit(mode,fit_rows);rows=infer(ROOT/(mode+'.axsr'),cal);thresholds=[-10**9,0]+sorted({r['prop']['margin'] for r in rows if r['prop']});best=max(thresholds,key=lambda t:(sum(r['f1'] for r in scored(mode,'cal',rows,t)),t));model['threshold']=best;model['calibration']=a.summarize(scored(mode,'cal',rows,best));manifest['models'][mode]=model;emit(event='fit',mode=mode,**model)
    emit(event='frozen',sha256=a.save(ROOT/'frozen.json',manifest))
    # External test bytes are fetched only after the models are frozen.
    path=ROOT/'dev-v2.0.json';url=f'https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/{REV}/dataset/dev-v2.0.json'
    with urllib.request.urlopen(url,timeout=45) as f:b=f.read(4370529)
    assert len(b)==4370528 and hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==BLOB;path.write_bytes(b);pt=SOURCE/'.axon-memory/m1-grounded-language-20261211';titles={a.normalize(r['title']) for n in ('train.json','dev.json') for r in json.loads((pt/n).read_bytes())['data']};texts={a.normalize(r['story']) for r in train0+dev0};pool=[];excluded=0
    for article in json.loads(b)['data']:
        for para in article['paragraphs']:
            text=para['context'];skip=a.normalize(article['title']) in titles or a.normalize(text) in texts
            for q in para['qas']:
                if skip:excluded+=1;continue
                refs=['unknown'] if q['is_impossible'] else [r['text'] for r in q['answers']];pool.append(dict(id=q['id'],story=article['title'],turn=q['id'],text=text,history='',question=q['question'],references=refs,answer=refs[0],impossible=q['is_impossible']))
    sample=[]
    for flag in (False,True):
        group=select([r for r in pool if r['impossible']==flag],256);sample.extend(group)
    if len(sample)!=512:
        receipt=dict(status='reserve_unavailable',excluded=excluded,pool=len(pool),available=len(sample),required=512,source_sha256=a.digest(path));a.save(ROOT/'exclusion.json',receipt);emit(event='reserve_unavailable',**receipt);return
    random.Random(SEED).shuffle(sample);a.save(ROOT/'external.json',dict(excluded=excluded,pool=len(pool),source_sha256=a.digest(path),rows=sample));emit(event='external',excluded=excluded,pool=len(pool),n=len(sample),sha256=a.digest(path))
    results=[]
    for mode,m in manifest['models'].items():
        model=ROOT/(mode+'.axsr');assert a.digest(model)==m['sha256'];rs=infer(model,sample);results.extend(scored(mode,'squad',rs,-10**9));results.extend(scored(mode+'-calibrated','squad',rs,m['threshold']))
    # summarize() uses QuAC as the family split marker; explicitly provide
    # answerable/impossible metrics for this different corpus instead.
    summaries=[]
    for mode in sorted({r['mode'] for r in results}):
        for name,flag in [('all',None),('answerable',False),('impossible',True)]:
            rs=[r for r in results if r['mode']==mode and (flag is None or r['impossible']==flag)];summary=dict(mode=mode,family=name,n=len(rs),exact=sum(r['exact'] for r in rs),f1=statistics.mean(r['f1'] for r in rs),emitted=sum(r['emitted'] for r in rs),median_us=statistics.median(r['us'] for r in rs));summaries.append(summary);emit(event='result',**summary)
    emit(event='completed',sha256=a.save(ROOT/'results.json',dict(summary=summaries,records=results)))
if __name__=='__main__':main()
