"""Matched native reader V1/V2 on untouched CoQA stories.

Use the previous checkpoint as the frozen V1 control, train V2 on exactly
the same fit stories/exposures and use the same disjoint calibration stories.
The previous 96 evaluation stories are excluded. No previous gold answers
are visible at inference. Report both utility and selective precision.
"""
import importlib.util
import hashlib
import json
from pathlib import Path
import random
import subprocess
import statistics

spec=importlib.util.spec_from_file_location('reader',Path(__file__).with_name('audit-m1-coqa-reader.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ROOT=a.ROOT


class ContextProcess(a.Process):
    def __init__(self,path):
        self.p=subprocess.Popen([str(a.EXE),str(path.resolve()),'--contextual'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1)
        assert self.p.stdout.readline().strip()=='READY'


def calibration(rows):
    thresholds=sorted({-1000000,0,4,8,16,32,64,128,256,512,1000000}|{p['margin']-1 for r in rows if (p:=r['proposal'])})
    # F1 utility vs selective reliability. The latter must have at least
    # 20 emissions and 80% exact precision on calibration, else refuse all.
    points=[]
    for t in thresholds:
        s,_=a.score(rows,t);points.append((t,s))
    utility=max(points,key=lambda p:(p[1]['f1'],p[0]))[0]
    safe=[(t,s) for t,s in points if s['emitted']>=20 and (s['emitted']-s['wrong_emitted'])/s['emitted']>=.8]
    selective=max(safe,key=lambda p:(p[1]['emitted'],p[0]))[0] if safe else 1000000000
    return utility,selective


def main():
    out=ROOT/'contextual-v2-campaign.json';assert not out.exists()
    train=a.unique(a.load('train'));dev=a.unique(a.load('validation'));dev_keys={a.key(r) for r in dev};train=[r for r in train if a.key(r) not in dev_keys]
    fit,cal,test=map(lambda r:list(a.questions(r)),(train[:256],train[256:320],dev[96:]))
    assert not {r['story'] for r in fit+cal}&{r['story'] for r in test}
    assert len(test)==6428
    a.emit(event='protocol',fit=len(fit),cal=len(cal),test=len(test),stories=len(dev)-96)
    path=ROOT/'local-context.axsr';assert not path.exists()
    p=ContextProcess(path);learned=unsupported=refused=0
    try:
        for epoch in range(3):
            rows=fit.copy();random.Random(74111+epoch).shuffle(rows)
            for r in rows:
                answer=r['answer'];normalized=a.norm(answer)
                if normalized in (['yes'],['no']):unsupported+=1;continue
                v=p.q('learn',question=r['question'],history=r['history'],text=r['text'],answer=None if normalized==['unknown'] else answer)
                if v.get('learned'):learned+=1
                elif 'error'in v:refused+=1
                else:unsupported+=1
            a.emit(event='epoch',epoch=epoch,learned=learned,unsupported=unsupported,refused=refused)
        assert p.q('save')=={'ok':True}
        before=a.infer(p,cal[:16],True)
    finally:p.close()
    summaries=[];records=[]
    for mode,checkpoint in [('v1',ROOT/'with-history.axsr'),('v2',path)]:
        p=a.Process(checkpoint)
        try:
            calibration_rows=a.infer(p,cal,True)
            if mode=='v2':assert [r['proposal'] for r in before]==[r['proposal'] for r in calibration_rows[:16]]
            utility,selective=calibration(calibration_rows)
            a.emit(event='calibration',mode=mode,utility=utility,selective=selective,stats=a.score(calibration_rows,utility)[0],safe=a.score(calibration_rows,selective)[0])
            predictions=a.infer(p,test,True)
        finally:p.close()
        for policy,t in [('utility',utility),('selective',selective)]:
            s,rs=a.score(predictions,t);s.update(mode=mode,policy=policy,threshold=t,bytes=checkpoint.stat().st_size,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            a.emit(event='test',**s);summaries.append(s)
            if policy=='utility':records.extend(dict(mode=mode,**r) for r in rs)
    with out.open('x',encoding='utf8') as f:json.dump(dict(summaries=summaries,records=records,learned=learned,unsupported=unsupported,refused=refused),f,separators=(',',':'))
    a.emit(event='frozen',sha256=hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':main()
