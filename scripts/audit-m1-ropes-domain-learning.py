"""Domain-learning and context ablation: fixed group-disjoint ROPES train split.

The official validation set has already been consumed; it is diagnostic only.
Do not use its labels for training, selection or threshold changes. No model
is promoted based on this diagnostic. Background shuffling measures reliance
on the background, not truth in a counterfactual situation.
"""
import hashlib,importlib.util,json,random,statistics,subprocess,sys,time,urllib.request
from pathlib import Path
s=importlib.util.spec_from_file_location('reader',Path(__file__).with_name('audit-m1-averaged-reader.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=Path('.axon-memory/m1-ropes-domain-learning-v1');REV='d59f1e2ee2b423d7c6ba71edd47fceb4158b07dd';SHA='5dd4781f69556326f366989e1e5df6603b43269388d5c2e22e0a7229c08df687';SEED=983711
def digest(x):return hashlib.sha256(x).hexdigest()
def key(r):return a.a.normalize(r['background'])
def row(r,mode):
    text=r['situation'] if mode=='situation' else r['question'] if mode=='question' else r['background']+'\n'+r['situation']
    refs=r['answers']['text'];assert refs
    return dict(id=r['id'],story=digest(key(r).encode()),turn=r['id'],text=text,question=r['question'],history='',answer=refs[0],references=refs,impossible=False)
def select(rows,n):return sorted(rows,key=lambda r:digest(f"{SEED}:{r['id']}".encode()))[:n]
def train(mode,rows):
    path=ROOT/(mode+'.axsr');p=a.a.coqa.Process.__new__(a.a.coqa.Process);p.p=subprocess.Popen([str(a.a.coqa.EXE),str(path.resolve()),'--anchored'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1);assert p.p.stdout.readline().strip()=='READY';start=time.perf_counter();learned=0;unsupported=0
    try:
        for epoch in range(3):
            order=rows.copy();random.Random(SEED+epoch).shuffle(order)
            for r in order:
                v=p.q('learn',question=r['question'],history='',text=r['text'],answer=r['answer']);learned+=v.get('learned') is True;unsupported+=v.get('learned') is not True
        assert p.q('save')=={'ok':True}
    finally:p.close()
    return dict(sha256=a.a.digest(path),learned=learned,unsupported=unsupported,seconds=time.perf_counter()-start,bytes=path.stat().st_size)
def evaluate(mode,rows,model=None):
    model=model or ROOT/(mode+'.axsr');preds=a.infer(model,rows);results=a.scored(mode,'ropes',preds,-10**9)
    return results,dict(n=len(results),exact=sum(r['exact'] for r in results),f1=statistics.mean(r['f1'] for r in results),emitted=sum(r['emitted'] for r in results),median_us=statistics.median(r['us'] for r in results))
def main():
    ROOT.mkdir();sys.path.insert(0,str(a.SOURCE/'.axon-memory/m1-grounded-language-20261211/arrow-cpu'));import pyarrow.parquet as pq
    protocol=dict(seed=SEED,revision=REV,sha256=SHA,policy='Hash normalized backgrounds to 80/20 partitions (modulo 5 == 0 held out). Deduplicate context/question triples. Select 4096 fit rows and up to 1024 held-out rows by seeded ID hash. Three epochs, raw argmax span, fixed settings. Train full, situation-only and question-only controls on same fit IDs; no external teacher. Official validation consumed diagnostic. Shuffle backgrounds on heldout full input without treating old labels as counterfactual truth.');a.a.save(ROOT/'protocol.json',protocol)
    path=ROOT/'train.parquet';url=f'https://huggingface.co/datasets/allenai/ropes/resolve/{REV}/plain_text/train-00000-of-00001.parquet'
    with urllib.request.urlopen(url,timeout=45) as f:b=f.read(1063607)
    assert len(b)==1063606 and digest(b)==SHA;path.write_bytes(b);raw=pq.read_table(path).to_pylist();rows=[];seen=set()
    for r in raw:
        k=tuple(a.a.normalize(r[x]) for x in ('background','situation','question'))
        if k in seen:continue
        seen.add(k);rows.append(r)
    test_groups={key(r) for r in rows if int(digest(f'{SEED}:{key(r)}'.encode())[:16],16)%5==0};fit=select([r for r in rows if key(r) not in test_groups],4096);test=select([r for r in rows if key(r) in test_groups],1024);assert len(fit)==4096 and test and not {key(r) for r in fit}&{key(r) for r in test}
    fit_situations={a.a.normalize(r['situation']) for r in fit};test=[r for r in test if a.a.normalize(r['situation']) not in fit_situations];assert test
    manifest=dict(protocol=protocol,fit=len(fit),test=len(test),fit_backgrounds=len({key(r) for r in fit}),test_backgrounds=len({key(r) for r in test}),fit_ids=[r['id'] for r in fit],test_ids=[r['id'] for r in test],models={});a.emit(event='split',**{k:v for k,v in manifest.items() if k not in ('protocol','fit_ids','test_ids','models')})
    for mode in ('full','situation','question'):
        model=train(mode,[row(r,mode) for r in fit]);manifest['models'][mode]=model;a.emit(event='fit',mode=mode,**model)
    a.emit(event='frozen',sha256=a.a.save(ROOT/'frozen.json',manifest));report={};records={}
    for mode in ('full','situation','question'):
        assert a.a.digest(ROOT/(mode+'.axsr'))==manifest['models'][mode]['sha256'];rs,m=evaluate(mode,[row(r,mode) for r in test]);records[mode]=rs;report[mode]=m;a.emit(event='heldout',mode=mode,**m)
    shuffled=[]
    for i,r in enumerate(test):
        j=next(j for j in range(1,len(test)) if key(test[(i+j)%len(test)])!=key(r));copy=dict(r,background=test[(i+j)%len(test)]['background']);shuffled.append(row(copy,'full'))
    rs,m=evaluate('full',shuffled);changed=sum(x['answer']!=y['answer'] for x,y in zip(rs,records['full']));report['shuffled_background']=dict(n=len(rs),changed=changed,unchanged=len(rs)-changed,median_us=m['median_us']);records['shuffled_background']=rs;a.emit(event='ablation',**report['shuffled_background']);a.emit(event='complete',sha256=a.a.save(ROOT/'results.json',dict(report=report,records=records)))
if __name__=='__main__':main()
