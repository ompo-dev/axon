"""Interactive recurrent language: cached decoding and new Portuguese experience.

No pretrained weights. Dialogue and grounded QA checkpoints remain separate
until an integrated lineage passes retention. Aya test is excluded from fit.
"""
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('scoped',Path(__file__).with_name('audit-m1-scoped-plasticity.py'))
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
e=s.e;u=s.u;g=s.g;torch=s.torch;F=s.F;D=u.D
ROOT=u.ROOT;OUT=ROOT/'interactive-language-20261214';SEED=20261214

class Cached:
    def __init__(self,model,ids):
        self.m=model;self.src=torch.tensor([ids]);self.enc,self.mask,self.mean=model.encode(self.src)
        self.state=torch.tanh(model.init(self.mean)).unsqueeze(0)
        self.scoped=hasattr(model,'local_query') and ids[-1]==5
    def step(self,token):
        m=self.m;x=torch.tensor([[token]]);h,self.state=m.rnn(torch.cat([m.emb(x),self.mean[:,None,:]],-1),self.state)
        q=m.query(h)
        if self.scoped:q=q+m.local_query(h)
        a=(q@self.enc.transpose(1,2)/math.sqrt(D)).masked_fill(~self.mask[:,None,:],-1e4).softmax(-1)
        both=torch.cat([h,a@self.enc],-1);z=torch.tanh(m.fuse(both))
        for adapter in m.adapters:z=z+adapter(z)
        if self.scoped:z=z+m.local_state(both)
        logits=F.linear(z,m.emb.weight,m.bias);gate=m.gate(both)
        if self.scoped:gate=gate+m.local_gate(both)
        p=gate.sigmoid().squeeze(-1);prob=logits[0,-1].softmax(-1)*p[0,-1]
        prob.scatter_add_(0,self.src[0],a[0,-1]*(1-p[0,-1]));prob[:2]=0;prob[3:len(u.SPECIAL)]=0
        return prob

@torch.no_grad()
def generate(model,t,src,limit=64):
    model.eval();c=Cached(model,src);ids=[];token=1
    for _ in range(limit):
        p=c.step(token);token=int(p.argmax())
        if token==2:break
        ids.append(token)
    return t.decode(ids).strip(),len(ids)

def load_models():
    t=u.Tokenizer.from_file(str(ROOT/'utterances-v1/tokenizer.json'))
    parent=u.Generator(t.get_vocab_size());parent.birth();parent.load_state_dict(torch.load(ROOT/'utterances-v1/model.pt',weights_only=True,map_location='cpu'));parent.eval()
    scoped=s.Scoped(t.get_vocab_size());scoped.birth();scoped.develop();scoped.load_state_dict(torch.load(ROOT/'scoped-plasticity-20261214-v3/model.pt',weights_only=True,map_location='cpu'));scoped.eval()
    return t,parent,scoped

def source(t,q):return [3]+t.encode(q).ids[:u.S-2]+[6]

def pairs(rows,t,limit=80):
    out=[]
    for q,a in rows:
        ids=t.encode(a).ids
        if not ids:continue
        target=ids+[2] if len(ids)<limit else ids[:limit]
        out.append((source(t,q),target))
    return out

def data():
    sys.path.insert(0,str(ROOT/'arrow-cpu'))
    import pyarrow.parquet as pq
    def read(split):
        p=ROOT/f'aya-{split}-00000-of-00001-port.parquet';rows=pq.read_table(p,columns=['inputs','targets','annotation_type']).to_pylist();g.emit(event='data',split=split,rows=len(rows),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        return [(r['inputs'].strip(),r['targets'].strip()) for r in rows if isinstance(r['inputs'],str) and isinstance(r['targets'],str) and r['inputs'].strip() and r['targets'].strip() and r['annotation_type']=='original-annotations']
    train=read('train');test=read('test');key=lambda s:' '.join(s.casefold().split());seen={key(q) for q,a in test};dedup={}
    for q,a in train:
        k=key(q)
        if k not in seen:dedup.setdefault(k,(q,a))
    fit=[];val=[]
    for k,row in sorted(dedup.items()):
        (val if int(hashlib.sha256(k.encode()).hexdigest()[:8],16)%10==0 else fit).append(row)
    g.emit(event='split',fit=len(fit),validation=len(val),test=len(test));return fit,val,test

@torch.no_grad()
def parity(model,src):
    c=Cached(model,src);prefix=[1];maximum=0.;equal=0
    for _ in range(24):
        z,a,p=model(torch.tensor([src]),torch.tensor([prefix]));prob=z[0,-1].softmax(-1)*p[0,-1];prob.scatter_add_(0,torch.tensor(src),a[0,-1]*(1-p[0,-1]));prob[:2]=0;prob[3:len(u.SPECIAL)]=0
        actual=c.step(prefix[-1]);maximum=max(maximum,float((prob-actual).abs().max()));equal+=int(prob.argmax()==actual.argmax());prefix.append(int(prob.argmax()))
    return maximum,equal

def quality(model,t,rows,limit=64):
    f1=0.;repeat=0;counts=[];examples=[]
    for q,a in rows:
        pred,n=generate(model,t,source(t,q),limit);w=g.norm(pred);counts.append(n);f1+=g.f1(pred,a);repeat+=int(len(w)>=4 and len(set(zip(w,w[1:],w[2:])))<len(w)-2)
        if len(examples)<4:examples.append(dict(question=q,generated=pred,reference=a[:400]))
    return dict(n=len(rows),f1=f1/max(1,len(rows)),repeated=repeat,mean_tokens=float(np.mean(counts)),examples=examples)

def main():
    OUT.mkdir(exist_ok=False);torch.manual_seed(SEED);torch.set_num_threads(4);torch.set_num_interop_threads(1);t,parent,scoped=load_models();fit,val,test=data();assert len(fit)>1000 and len(val)>50 and len(test)>20
    rng=np.random.default_rng(SEED);pick=lambda a,n:[a[i] for i in rng.choice(len(a),min(len(a),n),replace=False)]
    train=pairs(fit,t);selection=pairs(pick(val,160),t);held=pairs(pick(test,100),t);examples=pick(test,32);_,oldval,oldtest=u.legacy.dialogues();oldret=pairs(oldval+oldtest,t,40)
    sources=[source(t,q) for q,a in pick(val,12)]+[e.source(t,'Qual é a cor?','A cor do objeto é azul.')]
    for name,model in [('parent',parent),('scoped',scoped)]:
        z=[parity(model,x) for x in sources];g.emit(event='cache_parity',model=name,max_probability_delta=max(v[0] for v in z),argmax_equal=sum(v[1] for v in z),steps=len(z)*24);assert max(v[0] for v in z)<1e-5 and all(v[1]==24 for v in z)
    # Same greedy token limit, identical outputs; timing excludes model loading.
    torch.set_num_threads(1)
    for name,fn in [('prefix',lambda x:(e.decode(parent,t,x,beam=1,limit=64),0)),('cached',lambda x:generate(parent,t,x,64))]:
        durations=[];texts=[];tokens=0
        for x in sources*2:
            start=time.perf_counter();a,n=fn(x);durations.append(time.perf_counter()-start);texts.append(a);tokens+=n
        if name=='prefix':reference=texts
        else:assert texts==reference
        g.emit(event='latency',method=name,n=len(texts),median_ms=statistics.median(durations)*1000,p95_ms=float(np.percentile(durations,95))*1000,seconds=sum(durations),tokens=tokens)
    torch.set_num_threads(4)
    base=e.nll(parent,selection);old=e.nll(parent,oldret);g.emit(event='baseline',aya_validation_bpt=base,old_dialogue_bpt=old,aya_test_bpt=e.nll(parent,held),quality=quality(parent,t,examples))
    child=copy.deepcopy(parent);opt=torch.optim.AdamW(child.parameters(),lr=.0015);oldtrain=pairs(u.legacy.dialogues()[0],t,40);best=base;winner=copy.deepcopy(parent.state_dict());start=time.perf_counter()
    for step in range(1000):
        rows=[train[int(rng.integers(len(train)))] for _ in range(20)]+[oldtrain[int(rng.integers(len(oldtrain)))] for _ in range(4)]
        src,x,y=u.pack(rows);child.train();loss=e.objective(child,src,x,y,False);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(child.parameters(),1.);opt.step()
        if (step+1)%200==0:
            score=e.nll(child,selection);ret=e.nll(child,oldret);ok=score<best and ret<=old+.15
            if ok:best=score;winner=copy.deepcopy(child.state_dict())
            g.emit(event='generation',step=step+1,aya_validation_bpt=score,retention_bpt=ret,admitted=ok,seconds=time.perf_counter()-start)
    child.load_state_dict(winner);child.eval();torch.save(child.state_dict(),OUT/'dialogue.pt')
    g.emit(event='final',aya_validation_bpt=e.nll(child,selection),aya_test_bpt=e.nll(child,held),retention_bpt=e.nll(child,oldret),quality=quality(child,t,examples),parameters=sum(p.numel() for p in child.parameters()),checkpoint_bytes=(OUT/'dialogue.pt').stat().st_size)
    for q in ('Olá, como você está?','O que é água?','Como posso aprender matemática?','Qual é a capital do Brasil?'):
        g.emit(event='sample',question=q,answer=generate(child,t,source(t,q),64)[0])

if __name__=='__main__':main()
