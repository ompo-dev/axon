"""Prequential route adaptation on frozen specialists, including fresh QQP."""
import hashlib,importlib.util,json,os,random,statistics,subprocess,time,urllib.request
from collections import Counter
from pathlib import Path
s=importlib.util.spec_from_file_location('transfer',Path(__file__).with_name('audit-m1-paws-route-transfer.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT;OUT=ROOT/'adaptive-council-v1';PROTOCOL=Path('evals/protocols/m1-adaptive-council-v1.json');P=json.loads(PROTOCOL.read_bytes());EXE=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/relation_council_probe.exe'
MODES=('lexical','ordered','aligned')
def digest(path):return a.a.digest(path)
def valid(r):return all(0<len(a.a.tokens(r[k]))<=64 and len(r[k].encode())<=8192 for k in ('a','b'))
def order(rows,domain):return sorted(rows,key=lambda r:hashlib.sha256(f"{P['seed']}:{domain}:{r['id']}".encode()).digest())
def source():
    paws_train=a.a.load('train');paws_val=a.a.load('validation');seen={a.a.key(r) for r in paws_train+paws_val};paws_test=a.a.fresh(a.a.load('test'),seen);all_paws=paws_train+paws_val+a.a.load('test');sentences={s for r in all_paws for s in a.a.key(r)}
    mrpc0=a.external('train')+a.external('validation');mrpc=a.a.fresh([r for r in mrpc0 if all(s not in sentences for s in a.a.key(r))],set());sentences.update(s for r in mrpc0 for s in a.a.key(r))
    path=OUT/'qqp-validation.parquet';url=f"{P['source']}/resolve/{P['revision']}/qqp/validation-00000-of-00001.parquet"
    if not path.exists():
        with urllib.request.urlopen(url,timeout=45) as r:b=r.read(5_000_001)
        assert len(b)<5_000_000 and hashlib.sha256(b).hexdigest()==P['qqp_validation_sha256'];path.write_bytes(b)
    assert digest(path)==P['qqp_validation_sha256'];raw=a.a.pq.read_table(path).to_pylist();assert len(raw)==40430
    qqp0=[dict(id=r['idx'],a=r['question1'],b=r['question2'],label=1-int(r['label'])) for r in raw];qqp=a.a.fresh([r for r in qqp0 if all(s not in sentences for s in a.a.key(r))],set());picked=[];used=set()
    for r in order(qqp,'qqp'):
        if not valid(r) or any(s in used for s in a.a.key(r)):continue
        picked.append(r);used.update(a.a.key(r))
        if len(picked)==1024:break
    groups={'paws':order([r for r in paws_test if valid(r)],'paws')[:1024],'mrpc':order([r for r in mrpc if valid(r)],'mrpc')[:1024],'qqp':picked};assert all(len(v)==1024 for v in groups.values())
    stream=[dict(**r,domain=d,phase=phase) for phase in range(2) for d,rows in groups.items() for r in rows[phase*512:(phase+1)*512]]
    return stream,dict(paws=len(paws_test),mrpc=len(mrpc),qqp_raw=len(qqp0),qqp_after_overlap_and_pair_dedup=len(qqp),qqp_selected=len(picked))
class Process(a.a.native.Process):
    def __init__(self,mode,snapshot=None):
        args=[str(EXE.resolve()),mode,*[str((ROOT/(m+'.axen')).resolve()) for m in MODES]]
        if snapshot is not None:args.append(str(snapshot.resolve()))
        self.p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf8',bufsize=1);assert self.p.stdout.readline().strip()=='READY',self.p.poll()
def run(mode,stream,reference=None):
    p=Process(mode);records=[];restores=0;predict_us=[];feedback_us=[];snapshot_bytes=0
    try:
        for i,r in enumerate(stream):
            start=time.perf_counter_ns();v=p.q('predict',premise=r['a'],hypothesis=r['b']);dt=(time.perf_counter_ns()-start)/1000;assert 'error' not in v,(i,v);assert v['ticket']==i+1
            if i==0 and reference is None:
                assert 'error' in p.q('snapshot');assert 'error' in p.q('feedback',ticket=v['ticket']+1,label=r['label']);assert 'error' in p.q('predict',premise=r['a'],hypothesis=r['b'])
            start=time.perf_counter_ns();f=p.q('feedback',ticket=v['ticket'],label=r['label']);ft=(time.perf_counter_ns()-start)/1000;assert 'error' not in f;assert f['predictions'][v['route']]==v['label'];assert f['correct']==[x==r['label'] for x in f['predictions']]
            if i==0 and reference is None:assert 'error' in p.q('feedback',ticket=v['ticket'],label=r['label'])
            result=dict(id=r['id'],domain=r['domain'],phase=r['phase'],expected=r['label'],prediction=v,feedback=f)
            if reference is not None:assert result==reference[i],(i,result,reference[i])
            records.append(result);predict_us.append(dt);feedback_us.append(ft)
            if reference is not None and (i+1)%256==0:
                b=bytes(p.q('snapshot'));snapshot_bytes=max(snapshot_bytes,len(b));path=OUT/f'{mode}-restart-{i+1}.axrc';assert not path.exists();path.write_bytes(b);p.close();p=Process(mode,path);assert bytes(p.q('snapshot'))==b;restores+=1
        final=bytes(p.q('snapshot'));snapshot_bytes=max(snapshot_bytes,len(final));path=OUT/(mode+('-resumed' if reference is not None else '')+'.axrc');assert not path.exists();path.write_bytes(final)
    finally:p.close()
    return records,dict(predict_median_us=statistics.median(predict_us),predict_p95_us=sorted(predict_us)[int(.95*len(predict_us))],feedback_median_us=statistics.median(feedback_us),feedback_p95_us=sorted(feedback_us)[int(.95*len(feedback_us))],restores=restores,snapshot_bytes=snapshot_bytes,final_sha256=digest(path))
def main():
    OUT.mkdir();manifest=ROOT/'frozen.json';assert digest(manifest)==P['parent_manifest_sha256'];models=json.loads(manifest.read_bytes())['models'];assert all(digest(ROOT/(m+'.axen'))==models[m]['sha256'] for m in MODES)
    stream,counts=source();a.a.write(OUT/'stream.json',dict(protocol_sha256=digest(PROTOCOL),counts=counts,rows=stream));a.a.emit(event='frozen_stream',sha256=digest(OUT/'stream.json'),counts=counts,n=len(stream))
    report={};records={}
    for mode in ('global','contextual'):
        main_run,timing=run(mode,stream);_,resumed=run(mode,stream,main_run);assert timing['final_sha256']==resumed['final_sha256'];records[mode]=main_run;report[mode]=dict(timing=timing,resumed=resumed,correct=sum(r['prediction']['label']==r['expected'] for r in main_run));a.a.emit(event='policy',mode=mode,**report[mode])
    assert all(a['feedback']==b['feedback'] for a,b in zip(records['global'],records['contextual']))
    blocks=[]
    for start in range(0,len(stream),512):
        rows=records['global'][start:start+512];other=records['contextual'][start:start+512];fixed=[sum(r['feedback']['correct'][i] for r in rows) for i in range(3)];major=sum(sum(r['feedback']['correct'])>=2 for r in rows)
        row=dict(domain=rows[0]['domain'],phase=rows[0]['phase'],n=len(rows),lexical=fixed[0],ordered=fixed[1],aligned=fixed[2],majority=major,oracle=max(fixed),global_correct=sum(r['prediction']['label']==r['expected'] for r in rows),contextual_correct=sum(r['prediction']['label']==r['expected'] for r in other),global_routes=dict(Counter(r['prediction']['route'] for r in rows)),contextual_routes=dict(Counter(r['prediction']['route'] for r in other)));blocks.append(row);a.a.emit(event='block',**row)
    result=dict(n=len(stream),counts=counts,policies=report,blocks=blocks,records=records);a.a.write(OUT/'results.json',result);a.a.emit(event='completed',sha256=digest(OUT/'results.json'),totals={k:sum(r[k] for r in blocks) for k in ('lexical','ordered','aligned','majority','oracle','global_correct','contextual_correct')})
if __name__=='__main__':main()
