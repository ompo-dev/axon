"""Native extractive conversational reader, with actual prior questions.

Train and calibration stories are disjoint; official validation is sampled
only after the protocol is fixed. No previous reference answer, rationale,
or current answer is sent to inference. All questions, including yes/no
and non-extractive answers, remain in the denominator. Primary-reference
EM/F1, not the official multi-reference leaderboard metric.
"""
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from urllib.request import urlopen

ROOT=Path('.axon-memory/m1-coqa-reader-v1')
REV='0d9e9952f1ef6e5415492d3d84b5873259137e3c'
SOURCES={'train':(11394343,'4272ee344ef27112c50237a1ae3b1c90e65e11a101d6874b2f57e4c08d147135'),'validation':(793144,'d66f4811dd137818923a3db7a629ce3cf9e73977b5e2541471311c1566bf349f')}
EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/span_reader_probe.exe'


def load(split):
    size,sha=SOURCES[split];path=ROOT/(split+'.parquet')
    if not path.exists():
        with urlopen('https://huggingface.co/datasets/stanfordnlp/coqa/resolve/'+REV+'/data/'+split+'-00000-of-00001.parquet',timeout=60) as f:b=f.read(size+1)
        assert len(b)==size and hashlib.sha256(b).hexdigest()==sha
        with path.open('xb') as f:f.write(b)
    assert path.stat().st_size==size and hashlib.sha256(path.read_bytes()).hexdigest()==sha
    sys.path.insert(0,str(Path('.axon-memory/m1-grounded-language-20261211/arrow-cpu').resolve()))
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def key(r):return hashlib.sha256(('axon-coqa-23172:'+r['story']).encode()).hexdigest()
def unique(rs):return sorted({key(r):r for r in rs}.values(),key=key)
def questions(rs):
    for r in rs:
        assert len(r['questions'])==len(r['answers']['input_text'])
        for i,(q,a) in enumerate(zip(r['questions'],r['answers']['input_text'])):
            yield dict(story=key(r),domain=r['source'],turn=i+1,text=r['story'],question=q,history=' '.join(r['questions'][max(0,i-2):i]),answer=a)


def norm(s):return [w for w in re.findall(r'[^\W_]+',s.casefold()) if w not in ('a','an','the')]
def measure(answer,expected):
    x,y=norm(answer),norm(expected);same=x==y
    if not x or not y:return int(same),float(same)
    shared=sum((Counter(x)&Counter(y)).values());return int(same),2*shared/(len(x)+len(y))


class Process:
    def __init__(self,path):
        self.p=subprocess.Popen([str(EXE),str(path.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
        assert self.p.stdout.readline().strip()=='READY'
    def q(self,op,**fields):
        self.p.stdin.write(json.dumps(dict(op=op,**fields),ensure_ascii=False)+'\n');self.p.stdin.flush();s=self.p.stdout.readline();assert s,self.p.poll();return json.loads(s)
    def close(self):
        if self.p.poll() is None:self.p.stdin.write('{"op":"exit"}\n');self.p.stdin.flush();self.p.wait(timeout=10)
        assert self.p.returncode==0,self.p.stderr.read()


def infer(p,rs,history):
    results=[]
    for r in rs:
        fields={k:r[k] for k in ('question','text','history')};fields['history']=fields['history'] if history else ''
        t=time.perf_counter_ns();v=p.q('read',**fields);us=(time.perf_counter_ns()-t)/1000
        prop=v.get('proposal')
        if prop:
            assert r['text'].encode()[prop['start']:prop['end']].decode()==prop['text']
        results.append(dict(story=r['story'],turn=r['turn'],domain=r['domain'],expected=r['answer'],proposal=prop,us=us,error=v.get('error')))
    return results


def score(rows,threshold):
    values=[]
    for r in rows:
        p=r['proposal'];answer=p['text'] if p and p['margin']>threshold else 'unknown'
        em,f1=measure(answer,r['expected']);values.append(dict(**r,answer=answer,em=em,f1=f1))
    n=len(values);return dict(n=n,exact=sum(r['em'] for r in values),f1=sum(r['f1'] for r in values)/n,emitted=sum(r['answer']!='unknown' for r in values),wrong_emitted=sum(r['answer']!='unknown' and not r['em'] for r in values),unknown_gold=sum(norm(r['expected'])==['unknown'] for r in values),unknown_correct=sum(norm(r['expected'])==['unknown'] and r['answer']=='unknown' for r in values),median_us=statistics.median(r['us'] for r in values)),values


def emit(**r):print(json.dumps(r),flush=True)
def main():
    ROOT.mkdir(exist_ok=True);out=ROOT/'campaign.json';assert not out.exists()
    train=unique(load('train'));dev=unique(load('validation'))
    # Official partitions can repeat passages across conversations. Exclude
    # every exact dev passage from acquisition before choosing train rows.
    dev_keys={key(r) for r in dev};before=len(train);train=[r for r in train if key(r) not in dev_keys]
    emit(event='deduplication',excluded_train_stories=before-len(train))
    fit,cal,test=train[:256],train[256:320],dev[:96]
    assert not {key(r) for r in fit+cal}&{key(r) for r in test}
    fit,cal,test=map(lambda r:list(questions(r)),(fit,cal,test));emit(event='protocol',fit=len(fit),cal=len(cal),test=len(test))
    records=[];summaries=[]
    for mode in ('without-history','with-history'):
        path=ROOT/(mode+'.axsr');assert not path.exists();p=Process(path)
        learned=unsupported=refused=0
        try:
            for epoch in range(3):
                rows=fit.copy();random.Random(74111+epoch).shuffle(rows)
                for r in rows:
                    a=r['answer'];normalized=norm(a)
                    # Yes/no requires entailment, not substring matching.
                    if normalized in (['yes'],['no']):unsupported+=1;continue
                    v=p.q('learn',question=r['question'],history=r['history'] if mode=='with-history' else '',text=r['text'],answer=None if normalized==['unknown'] else a)
                    if v.get('learned'):learned+=1
                    elif 'error' in v:refused+=1
                    else:unsupported+=1
                emit(event='epoch',mode=mode,epoch=epoch,learned=learned,unsupported=unsupported,refused=refused)
            assert p.q('save')=={'ok':True}
            calibration=infer(p,cal,mode=='with-history')
            # Choose threshold by mean primary-reference F1, only on cal.
            thresholds=[-1000000,0,4,8,16,32,64,128,256,512,1000000]
            threshold=max(thresholds,key=lambda x:(score(calibration,x)[0]['f1'],x))
            before=infer(p,test[:16],mode=='with-history')
        finally:p.close()
        restored=Process(path)
        try:
            predictions=infer(restored,test,mode=='with-history')
        finally:restored.close()
        assert [r['proposal'] for r in before]==[r['proposal'] for r in predictions[:16]]
        stats,rs=score(predictions,threshold);stats.update(mode=mode,threshold=threshold,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),learned=learned,unsupported=unsupported,refused_training=refused)
        emit(event='test',**stats);summaries.append(stats);records.extend(dict(mode=mode,**r) for r in rs)
    # Transparent control: choose the highest-overlap sentence, not a
    # supervised answer. Same stories/questions, no label at scoring time.
    baseline=[]
    for r in test:
        q=set(norm(r['question']));sentences=[s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',r['text']) if s.strip()]
        text=max(sentences,key=lambda s:len(q&set(norm(s)))/max(1,len(norm(s)))**.5,default='unknown');em,f1=measure(text,r['answer']);baseline.append((em,f1))
    control=dict(mode='lexical-sentence',n=len(baseline),exact=sum(x for x,_ in baseline),f1=sum(y for _,y in baseline)/len(baseline));emit(event='test',**control);summaries.append(control)
    with out.open('x',encoding='utf8') as f:json.dump(dict(protocol=dict(fit=len(fit),cal=len(cal),test=len(test)),summaries=summaries,records=records),f,separators=(',',':'))
    emit(event='frozen',sha256=hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':main()
