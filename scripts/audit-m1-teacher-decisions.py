"""Small behavioral distillation diagnostic, not a general Qwen replacement.

Teacher chooses entailment/non-entailment on fixed HANS examples. Learn
from teacher responses only, then compare to teacher and gold on disjoint
families. HANS has been consumed in prior campaigns. No gold enters fit.
"""
import csv,hashlib,importlib.util,io,json,random,re,socket,statistics,subprocess,time,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
s=importlib.util.spec_from_file_location('llm',Path(__file__).with_name('audit-m1-contextual-assimilation.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=Path('.axon-memory/m1-teacher-decisions-v1');SOURCE=Path('.axon-memory/m1-entailment-v1')
def rows(name):
    b=(SOURCE/name).read_bytes();expected={'hans-train.tsv':'49245bd5fdb0b185dcbfbf48f0f16513c62ad5bc9fad0b8800dc48d6818ee5cf','hans.tsv':'c55b62feef9913070e88f38938dc2492018c945ac81f70139346472494124e79'};assert hashlib.sha256(b).hexdigest()==expected[name];return list(csv.DictReader(io.StringIO(b.decode()),delimiter='\t'))
def select():
    train=rows('hans-train.tsv');test=rows('hans.tsv');families=sorted({r['subcase'] for r in train});rng=random.Random(817331);rng.shuffle(families);hold=set(families[:6]);out=[]
    for split,rs,n in [('train',train,4),('test',test,4)]:
        groups=defaultdict(list)
        for r in rs:
            if (r['subcase'] in hold)==(split=='test'):groups[r['subcase']].append(r)
        for family,g in sorted(groups.items()):
            for r in rng.sample(g,n):out.append(dict(split=split,family=family,premise=r['sentence1'],hypothesis=r['sentence2'],gold=int(r['gold_label']=='entailment')))
    return out
def features(r):
    p=re.findall(r'[a-z]+',r['premise'].lower());h=re.findall(r'[a-z]+',r['hypothesis'].lower());ps=set(p);hs=set(h);n=max(len(h),1);b=set(zip(p,p[1:]));z=set(zip(h,h[1:]));return np.asarray([1,len(h)/32,len(p)/32,len(hs&ps)/max(len(hs),1),len(z&b)/max(len(z),1),float(any(p[i:i+len(h)]==h for i in range(len(p)))),float(p==h),float(h[0]==p[0]),float(h[-1]==p[-1])],np.float64)
def main():
    calibrated='--calibrated' in sys.argv;suffix='-calibrated' if calibrated else ''
    ROOT.mkdir(exist_ok=True);out=ROOT/('campaign'+suffix+'.json');assert not out.exists();records=select();weights=a.SOURCE/'Qwen3-0.6B-Q8_0.gguf';assert hashlib.sha256(weights.read_bytes()).hexdigest()==a.SHA;exe=next((a.SOURCE/'llama').rglob('llama-server.exe'))
    demos=[]
    if calibrated:
        families={r['family'] for r in records if r['split']=='train'};used={(r['premise'],r['hypothesis']) for r in records};source=[r for r in rows('hans-train.tsv') if r['subcase'] in families and (r['sentence1'],r['sentence2']) not in used];rng=random.Random(83771)
        for label in ('entailment','non-entailment'):
            demos.extend(rng.sample([r for r in source if r['gold_label']==label],2))
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    with (ROOT/('teacher'+suffix+'.log')).open('x',encoding='utf8') as log:
        p=subprocess.Popen([str(exe.resolve()),'-m',str(weights.resolve()),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','4','-tb','4','-c','1024','-np','1'],stdout=log,stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None:raise RuntimeError('teacher exited')
                try:
                    if a.request(port,'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.25)
            else:raise RuntimeError('health timeout')
            for i,r in enumerate(records):
                if calibrated:
                    flip=bool(i%2);yes,no=('B','A') if flip else ('A','B');prefix='Decide whether the hypothesis must be true if the premise is true. Answer '+yes+' for entailment, '+no+' otherwise.\n';examples='\n'.join('Premise: '+d['sentence1']+'\nHypothesis: '+d['sentence2']+'\nAnswer: '+(yes if d['gold_label']=='entailment' else no) for d in demos);prompt='<|im_start|>system\nYou classify logical entailment. Follow the examples. Output only A or B.<|im_end|>\n<|im_start|>user\n'+prefix+examples+'\nPremise: '+r['premise']+'\nHypothesis: '+r['hypothesis']+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                else:yes,no='A','B';prompt='Decide whether the hypothesis must be true if the premise is true. Answer A for entailment, B otherwise.\nPremise: '+r['premise']+'\nHypothesis: '+r['hypothesis']+'\nAnswer:'
                t=time.perf_counter();v=a.request(port,'completion',dict(prompt=prompt,n_predict=1,temperature=0,cache_prompt=True,grammar='root ::= "A" | "B" | " A" | " B"'));r['teacher']={yes:1,no:0}.get(v['content'].strip());r['ms']=(time.perf_counter()-t)*1000
                if (i+1)%16==0:print('teacher',i+1,'/',len(records),flush=True)
        finally:p.terminate();p.wait(timeout=15)
    train=[r for r in records if r['split']=='train' and r['teacher'] is not None];test=[r for r in records if r['split']=='test'];assert train and test;X=np.stack([features(r) for r in train]);y=np.asarray([r['teacher'] for r in train]);w=np.linalg.solve(X.T@X+np.eye(X.shape[1])*.1,X.T@y);pred=np.stack([features(r) for r in test])@w
    for r,v in zip(test,pred):r['student']=int(v>=.5);r['score']=float(v)
    result=dict(train=len(train),test=len(test),train_teacher_correct=sum(r['teacher']==r['gold'] for r in train),teacher_correct=sum(r['teacher']==r['gold'] for r in test),student_correct=sum(r['student']==r['gold'] for r in test),agreement=sum(r['student']==r['teacher'] for r in test),teacher_refused=sum(r['teacher'] is None for r in test),teacher_median_ms=statistics.median(r['ms'] for r in test),weights=w.tolist(),test_families=sorted({r['family'] for r in test}));print(json.dumps(result),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(summary=result,records=records,demos=demos),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
