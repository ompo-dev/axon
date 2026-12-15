"""Train a question-conditioned neural reader from random initialization.

CPU PyTorch is an isolated training dependency, not an AXON runtime dependency.
Data and checkpoints remain in .axon-memory. No pretrained weights.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import copy
import csv
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path('.axon-memory/m1-grounded-language-20261211')
sys.path.insert(0,str(ROOT/'torch-cpu'))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

spec=importlib.util.spec_from_file_location('grounded',Path(__file__).with_name('audit-m1-grounded-evolution.py'))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
SEED=20261211
WIDTH=48
MAX_CONTEXT=288
MAX_QUESTION=40
MAX_SPAN=12
BATCH=32
OUT=ROOT/os.environ.get('AXON_ALIGNED_RUN','aligned-v1').strip()

def emit(**k):g.emit(**k)
def tokens(s):return list(g.WORD.finditer(s))

class Encoder:
    def __init__(self,fit):
        contexts={r[1] for r in fit};counts=Counter();df=Counter()
        for p in contexts:
            w=[m.group().lower() for m in tokens(p)];counts.update(w);df.update(set(w))
        for r in fit:counts.update(m.group().lower() for m in tokens(r[2]))
        self.vocab={v:i+2 for i,(v,_) in enumerate(counts.most_common(18000))}
        self.idf={w:float(math.log1p(len(contexts)/(1+n))/10) for w,n in df.items()}
    def encode(self,matches):
        words=[m.group().lower() for m in matches]
        a=np.zeros((len(words),3),np.int32)
        for i,w in enumerate(words):
            a[i]=(self.vocab.get(w,1),1+g.hash_int('p:'+w[:4])%2047,1+g.hash_int('s:'+w[-4:])%2047)
        return a,words
    def row(self,row):
        _,context,question,answers,_=row
        cm=tokens(context)[:MAX_CONTEXT];qm=tokens(question)[:MAX_QUESTION]
        if not cm or not qm:return None
        c,cw=self.encode(cm);q,qw=self.encode(qm);qs=set(qw);prefix={w[:5] for w in qs if len(w)>=5}
        weights=np.array([self.idf.get(w,.5) if w in qs else 0. for w in cw],np.float32)
        cs=np.zeros(len(cw),np.float32);a=0
        for i,w in enumerate(cw):
            if w in ('.','!','?',';') or i==len(cw)-1:
                cs[a:i+1]=sum({cw[j]:weights[j] for j in range(a,i+1)}.values())/max(1.,sum(self.idf.get(v,.5) for v in qs));a=i+1
        # Generic orthographic and question-alignment observations, not answer rules.
        feat=np.array([[float(w in qs),float(len(w)>=5 and w[:5] in prefix),
            float(m.group()[0].isupper()),float(any(x.isdigit() for x in w)),
            float(w.isalnum()),self.idf.get(w,.5),min(len(w),20)/20,
            i/max(1,len(cw)-1),float(cs[i]),float(weights[i])] for i,(w,m) in enumerate(zip(cw,cm))],np.float32)
        # Translated annotations have unreliable offsets. Match normalized spans.
        gold={g.norm(a) for a in answers};gold.discard(())
        positive=[]
        for i in range(len(cw)):
            if not cw[i].isalnum():continue
            accum=[]
            for j in range(i,min(i+MAX_SPAN,len(cw))):
                if cw[j].isalnum():accum.append(cw[j])
                if tuple(accum) in gold and cw[j].isalnum():positive.append((i,j-i))
        return (row,c,q,feat,positive,cm)


def batch(rows,device,negative=False,idf=None):
    b=len(rows);n=max(len(r[1]) for r in rows);m=max(len(r[2]) for r in rows)
    c=np.zeros((b,n,3),np.int64);q=np.zeros((b,m,3),np.int64)
    feat=np.zeros((b,n,10),np.float32);gold=np.zeros((b,n*MAX_SPAN+1),bool)
    for i,(_,ci,qi,fi,ans,_) in enumerate(rows):
        c[i,:len(ci)]=ci;q[i,:len(qi)]=qi;feat[i,:len(ci)]=fi
        for j,k in ans:gold[i,j*MAX_SPAN+k]=True
        if not ans:gold[i,-1]=True
    if negative and b>1:
        assert idf is not None
        # Replace questions for a deterministic subset; recompute all
        # question-dependent features so there is no stale-feature shortcut.
        for i in range(0,b,5):
            j=(i+b//2)%b
            if rows[i][0][1]==rows[j][0][1]:continue
            q[i]=0;q[i,:len(rows[j][2])]=rows[j][2]
            cw=[v.group().lower() for v in rows[i][-1]];qw=set(v.group().lower() for v in tokens(rows[j][0][2]));pre={v[:5] for v in qw if len(v)>=5}
            feat[i,:len(cw),0]=[v in qw for v in cw];feat[i,:len(cw),1]=[len(v)>=5 and v[:5] in pre for v in cw]
            feat[i,:len(cw),9]=feat[i,:len(cw),0]*feat[i,:len(cw),5]
            weight=feat[i,:len(cw),9];den=max(1.,sum(idf.get(v,.5) for v in qw))
            at=0
            for k,v in enumerate(cw):
                if v in ('.','!','?',';') or k==len(cw)-1:
                    feat[i,at:k+1,8]=sum({cw[t]:weight[t] for t in range(at,k+1)}.values())/den;at=k+1
            gold[i]=False;gold[i,-1]=True
    return tuple(torch.from_numpy(v).to(device) for v in (c,q,feat,gold))


class Local(nn.Module):
    def __init__(self,d,dilation):
        super().__init__();self.conv=nn.Conv1d(d,d*2,3,padding=dilation,dilation=dilation);self.norm=nn.LayerNorm(d)
    def forward(self,x,mask):
        a,b=self.conv(x.transpose(1,2)).transpose(1,2).chunk(2,-1)
        return self.norm(x+torch.tanh(a)*torch.sigmoid(b))*mask.unsqueeze(-1)


class Reader(nn.Module):
    def __init__(self,vocab):
        super().__init__();d=WIDTH
        self.word=nn.Embedding(vocab,d,padding_idx=0);self.prefix=nn.Embedding(2048,12,padding_idx=0);self.suffix=nn.Embedding(2048,12,padding_idx=0)
        self.inp=nn.Linear(d+24,d);self.lexical=Local(d,1)
        self.merge=nn.Linear(d*4+10,d);self.local=nn.ModuleList([Local(d,1),Local(d,3)])
        self.adapters=nn.ModuleList();self.start=nn.Linear(d,1);self.end=nn.Linear(d,1);self.null=nn.Linear(d*2,1);self.length=nn.Parameter(torch.zeros(MAX_SPAN))
    def birth(self,width):
        new=nn.Sequential(nn.Linear(WIDTH,width),nn.Tanh(),nn.Linear(width,WIDTH,bias=False));nn.init.zeros_(new[-1].weight);self.adapters.append(new)
    def embed(self,x):
        mask=x[...,0]!=0;z=self.inp(torch.cat([self.word(x[...,0]),self.prefix(x[...,1]),self.suffix(x[...,2])],-1))*mask.unsqueeze(-1)
        return self.lexical(z,mask),mask
    def forward(self,c,q,feat):
        c0,cm=self.embed(c);q0,qm=self.embed(q)
        global_q=(q0*qm.unsqueeze(-1)).sum(1)/qm.sum(1,keepdim=True).clamp_min(1)
        score=c0@q0.transpose(1,2)/math.sqrt(WIDTH)
        exact=(c[:,:,0,None]==q[:,None,:,0])&(c[:,:,0,None]>1)
        score=(score+2*exact).masked_fill(~qm[:,None,:],-1e4)
        aligned=score.softmax(-1)@q0
        h=F.gelu(self.merge(torch.cat([c0,aligned,c0*aligned,global_q[:,None,:].expand_as(c0),feat],-1)))*cm.unsqueeze(-1)
        for cell in self.local:h=cell(h,cm)
        for adapter in self.adapters:h=(h+adapter(h))*cm.unsqueeze(-1)
        st=self.start(h).squeeze(-1);en=self.end(h).squeeze(-1);scores=[];n=c.shape[1]
        for k in range(MAX_SPAN):
            if k>=n:scores.append(torch.full_like(st,-1e4));continue
            v=st[:,:n-k]+en[:,k:]+self.length[k];v=v.masked_fill(~(cm[:,:n-k]&cm[:,k:]),-1e4)
            scores.append(F.pad(v,(0,k),value=-1e4))
        pooled=h.masked_fill(~cm.unsqueeze(-1),-1e4).amax(1)
        null=self.null(torch.cat([pooled,global_q],-1))
        return torch.cat([torch.stack(scores,-1).flatten(1),null],1)


def score_rows(model,rows,device):
    model.eval();exact=0;soft=0.;oracle=0;answered=0;errors=[];examples=[]
    with torch.no_grad():
        for start in range(0,len(rows),BATCH):
            sub=[r for r in rows[start:start+BATCH] if r is not None]
            if not sub:continue
            c,q,f,y=batch(sub,device);z=model(c,q,f).cpu().numpy()
            for i,r in enumerate(sub):
                row,_,_,_,pos,cm=r;oracle+=bool(pos);p=int(np.argmax(z[i]));a=''
                if p!=z.shape[1]-1:
                    j,k=divmod(p,MAX_SPAN);answered+=1
                    if j+k<len(cm):a=row[1][cm[j].start():cm[j+k].end()]
                ok=g.norm(a) in {g.norm(v) for v in row[3]};exact+=int(ok);soft+=max((g.f1(a,v) for v in row[3]),default=0.)
                if ok and len(examples)<3:examples.append(dict(question=row[2],answer=a,reference=row[3]))
    return dict(n=len(rows),exact=exact,f1=soft/len(rows),oracle=oracle,answered=answered,examples=examples)


def train(model,rows,device,seed,steps,idf):
    rng=np.random.default_rng(seed);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    model.train();t=time.perf_counter();losses=[]
    for i in range(steps):
        ids=rng.choice(len(rows),BATCH,replace=len(rows)<BATCH);sub=[rows[j] for j in ids]
        c,q,f,y=batch(sub,device,negative=True,idf=idf);z=model(c,q,f)
        loss=(torch.logsumexp(z,1)-torch.logsumexp(z.masked_fill(~y,-1e4),1)).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        if (i+1)%50==0:emit(event='train_progress',step=i+1,total=steps,loss=sum(losses[-50:])/len(losses[-50:]),seconds=time.perf_counter()-t)
    return time.perf_counter()-t


def lari_rows():
    path=ROOT/'lari.csv';assert hashlib.sha256(path.read_bytes()).hexdigest()=='9a3a5b1ae2ccf3b96ed88f72c0536e568047b849aae43f2454fdfd6e28947bd5'
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [(r['capitulo'],r['contexto'],r['pergunta'],(r['resposta'],),str(i)) for i,r in enumerate(csv.DictReader(f)) if r['pergunta'] and r['contexto'] and r['resposta']]


def main():
    OUT.mkdir(exist_ok=False);torch.manual_seed(SEED);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    device=torch.device('cpu');rng=np.random.default_rng(SEED);raw=g.load('train');dev=g.load('dev')
    fit=[r for r in raw if g.hash_int(r[0])%10<8];valid=[r for r in raw if g.hash_int(r[0])%10>=8]
    def pick(rows,n,rg):return [rows[i] for i in rg.choice(len(rows),min(n,len(rows)),replace=False)]
    fit=pick(fit,14000,rng);valid=pick(valid,500,rng);encoder=Encoder(fit)
    t=time.perf_counter();train_rows=[p for r in fit if (p:=encoder.row(r)) is not None and p[4]];sel=[encoder.row(r) for r in valid]
    emit(event='prepared',torch=torch.__version__,fit=len(train_rows),selection=len(sel),vocab=len(encoder.vocab)+2,seconds=time.perf_counter()-t)
    model=Reader(len(encoder.vocab)+2).to(device);best=score_rows(model,sel,device)['f1'];best_old=0.;seen=[]
    for gen,chunk in enumerate(np.array_split(np.arange(len(train_rows)),3)):
        pool=[train_rows[i] for i in chunk];pool += [seen[i] for i in rng.choice(len(seen),min(len(seen),len(pool)//2),replace=False)] if seen else []
        seen.extend(train_rows[i] for i in chunk);candidates=[]
        # Same examples and optimizer reset; optional new residual neurons.
        for grow in (False,True):
            child=copy.deepcopy(model)
            if grow:
                child.birth(32)
                c,q,f,_=batch([r for r in sel[:4] if r is not None],device)
                with torch.no_grad():assert torch.max(abs(model(c,q,f)-child(c,q,f))).item()<1e-5
            elapsed=train(child,pool,device,SEED+gen,100,encoder.idf)
            old=score_rows(child,sel[:125],device);val=score_rows(child,sel,device);eligible=old['f1']>=best_old-.015
            candidates.append((val['f1'],not grow,child,old,val,eligible))
            emit(event='candidate',generation=gen,grow=grow,adapters=len(child.adapters),parameters=sum(p.numel() for p in child.parameters()),old=old,selection=val,admissible=eligible,seconds=elapsed)
        good=[v for v in candidates if v[-1] and v[0]>best+.0005]
        if good:
            win=max(good,key=lambda v:(v[0],v[1]));best=win[0];model=win[2];best_old=max(best_old,win[3]['f1'])
        emit(event='generation',generation=gen,accepted=bool(good),adapters=len(model.adapters),selection=score_rows(model,sel,device))
        torch.save(model.state_dict(),OUT/f'gen{gen}.pt')
    outer=[encoder.row(r) for r in pick(dev,1000,np.random.default_rng(SEED+909))]
    lari=[encoder.row(r) for r in lari_rows()]
    emit(event='final',squad=score_rows(model,outer,device),lari=score_rows(model,lari,device),parameters=sum(p.numel() for p in model.parameters()),adapters=len(model.adapters))
    with (OUT/'encoder.json').open('x',encoding='utf-8') as f:json.dump(dict(vocab=encoder.vocab,idf=encoder.idf,adapters=len(model.adapters)),f,ensure_ascii=False)

if __name__=='__main__':main()
