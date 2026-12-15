"""From-scratch recurrent pointer/generator with learned BPE and mutable neurons.

Experimental training only. Never uses external inference or pretrained weights.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import copy
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path('.axon-memory/m1-grounded-language-20261211')
for package in ('torch-cpu','tokenizers-cpu'):sys.path.insert(0,str(ROOT/package))
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders

def module(name,path):
    s=importlib.util.spec_from_file_location(name,Path(__file__).with_name(path));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
s=module('sentences','audit-m1-semantic-sentences.py');g=s.g
legacy=module('development','audit-m1-neural-development.py')
SEED=20261211;D=128;B=24;S=160;T=40
OUT=ROOT/'utterances-v1'
SPECIAL=['<pad>','<bos>','<eos>','<question>','<evidence>','<answer>','<say>','<text>']

def emit(**k):g.emit(**k)
def build_tokenizer(texts):
    t=Tokenizer(models.BPE(unk_token=None));t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);t.decoder=decoders.ByteLevel()
    t.train_from_iterator(texts,trainers.BpeTrainer(vocab_size=2048,min_frequency=2,special_tokens=SPECIAL,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    assert [t.token_to_id(v) for v in SPECIAL]==list(range(len(SPECIAL)));return t

def make_pairs(rows,t):
    out=[]
    for row in rows:
        ss,y=s.evidence(row)
        if not y.any():continue
        evidence=ss[int(np.flatnonzero(y)[0])];answer=row[3][0]
        q=t.encode(row[2]).ids[:48];e=t.encode(evidence).ids[:S-52]
        target=t.encode(answer).ids[:T-1];long=t.encode(evidence).ids[:T-1]
        if target and long:out.append(([3]+q+[4]+e,target+[2],long+[2]))
    return out

def pack(rows):
    src=np.zeros((len(rows),max(len(x) for x,y in rows)),np.int64);y=np.zeros((len(rows),max(len(y) for x,y in rows)),np.int64)
    for i,(a,b) in enumerate(rows):src[i,:len(a)]=a;y[i,:len(b)]=b
    x=np.concatenate([np.ones((len(rows),1),np.int64),y[:,:-1]],axis=1)
    return tuple(torch.from_numpy(v) for v in (src,x,y))

class Generator(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.emb=nn.Embedding(vocab,D,padding_idx=0);self.encoder=nn.Conv1d(D,D,3,padding=1);self.norm=nn.LayerNorm(D)
        self.init=nn.Linear(D,D);self.rnn=nn.GRU(D*2,D,batch_first=True);self.query=nn.Linear(D,D,bias=False)
        self.fuse=nn.Linear(2*D,D);self.gate=nn.Linear(2*D,1);self.bias=nn.Parameter(torch.zeros(vocab));self.adapters=nn.ModuleList()
    def birth(self):
        a=nn.Sequential(nn.Linear(D,32),nn.Tanh(),nn.Linear(32,D,bias=False));nn.init.zeros_(a[-1].weight);self.adapters.append(a)
    def encode(self,src):
        mask=src!=0;e=self.emb(src);e=self.norm(e+torch.tanh(self.encoder(e.transpose(1,2)).transpose(1,2)))*mask.unsqueeze(-1)
        mean=e.sum(1)/mask.sum(1,keepdim=True).clamp_min(1);return e,mask,mean
    def forward(self,src,x):
        enc,mask,mean=self.encode(src);h,_=self.rnn(torch.cat([self.emb(x),mean[:,None,:].expand(-1,x.shape[1],-1)],-1),torch.tanh(self.init(mean)).unsqueeze(0))
        att=(self.query(h)@enc.transpose(1,2)/math.sqrt(D)).masked_fill(~mask[:,None,:],-1e4).softmax(-1)
        both=torch.cat([h,att@enc],-1);z=torch.tanh(self.fuse(both))
        for a in self.adapters:z=z+a(z)
        logits=F.linear(z,self.emb.weight,self.bias);gate=torch.sigmoid(self.gate(both)).squeeze(-1)
        return logits,att,gate
    def loss(self,src,x,y):
        logits,att,gate=self(src,x);p=logits.softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
        copy_p=(att*(src[:,None,:]==y[:,:,None])).sum(-1);p=(gate*p+(1-gate)*copy_p).clamp_min(1e-9)
        mask=y!=0;return -(p.log()*mask).sum()/mask.sum().clamp_min(1)
    @torch.no_grad()
    def generate(self,src,tok,limit=32):
        src=torch.tensor([src]);x=torch.ones((1,1),dtype=torch.long);out=[]
        for _ in range(limit):
            z,a,p=self(src,x);prob=z[0,-1].softmax(-1)*p[0,-1];prob.scatter_add_(0,src[0],a[0,-1]*(1-p[0,-1]));prob[:2]=0;prob[3:len(SPECIAL)]=0
            k=int(prob.argmax());
            if k==2:break
            out.append(k);x=torch.cat([x,torch.tensor([[k]])],1)
        return tok.decode(out)

def main():
    OUT.mkdir(exist_ok=False);torch.manual_seed(SEED);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    rng=np.random.default_rng(SEED);raw=g.load('train');dev=g.load('dev');fit=[r for r in raw if g.hash_int(r[0])%10<8];held=[r for r in raw if g.hash_int(r[0])%10>=8]
    dialogue,dialogue_held,dialogue_test=legacy.dialogues();contexts=sorted({r[1] for r in fit});t=build_tokenizer(contexts+[v for p in dialogue for v in p]);t.save(str(OUT/'tokenizer.json'))
    def choose(rows,n,rg):return [rows[i] for i in rg.choice(len(rows),min(len(rows),n),replace=False)]
    pairs=make_pairs(choose(fit,18000,rng),t);val=make_pairs(choose(held,400,rng),t)
    corpus=np.asarray([i for ctx in contexts for i in t.encode(ctx).ids+[2]],np.int32)
    conv=[([3]+t.encode(q).ids[:S-2]+[6],t.encode(a).ids[:T-1]+[2]) for q,a in dialogue]
    conv_val=[([3]+t.encode(q).ids[:S-2]+[6],t.encode(a).ids[:T-1]+[2]) for q,a in dialogue_held]
    val_short=[(a+[5],b) for a,b,c in val];val_long=[(a+[6],c) for a,b,c in val]
    emit(event='prepared',vocab=t.get_vocab_size(),pairs=len(pairs),tokens=len(corpus),dialogues=len(conv),selection=len(val))
    def batches(seed,count):
        r=np.random.default_rng(seed)
        for step in range(count):
            rows=[]
            for _ in range(B):
                u=r.random()
                if u<.25:
                    i=int(r.integers(len(corpus)-T-32));rows.append(([7]+corpus[i:i+32].tolist(),corpus[i+32:i+32+T].tolist()))
                elif u<.40:rows.append(conv[int(r.integers(len(conv)))])
                else:
                    a,b,c=pairs[int(r.integers(len(pairs)))];rows.append((a+([5] if u<.75 else [6]),b if u<.75 else c))
            yield pack(rows)
    @torch.no_grad()
    def evaluate(model,rows):
        model.eval();loss=0.;n=0
        for i in range(0,len(rows),B):
            src,x,y=pack(rows[i:i+B]);count=int((y!=0).sum());loss+=float(model.loss(src,x,y))*count;n+=count
        return loss/max(1,n)/math.log(2)
    def train(model,seed,steps):
        opt=torch.optim.AdamW(model.parameters(),lr=.002);model.train();start=time.perf_counter()
        for i,(src,x,y) in enumerate(batches(seed,steps)):
            loss=model.loss(src,x,y);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            if (i+1)%100==0:emit(event='progress',step=i+1,steps=steps,loss=float(loss.detach()),seconds=time.perf_counter()-start)
    def measure(model):return [evaluate(model,r) for r in (val_short,val_long,conv_val)]
    parent=Generator(t.get_vocab_size());emit(event='birth',selection=measure(parent));train(parent,SEED,400);baseline=measure(parent);emit(event='parent',selection=baseline)
    contenders=[]
    for grow in (False,True):
        child=copy.deepcopy(parent)
        if grow:
            child.birth();a,x,y=pack(val_short[:4]);parent.eval();child.eval()
            with torch.no_grad():assert torch.max(abs(parent(a,x)[0]-child(a,x)[0])).item()<1e-5
        train(child,SEED+1,250);m=measure(child);emit(event='candidate',grow=grow,selection=m);contenders.append((sum(m),not grow,child))
    best=min(contenders,key=lambda v:(v[0],not v[1]));parent=best[2];torch.save(parent.state_dict(),OUT/'model.pt')
    parent.eval();emit(event='final_selection',adapters=len(parent.adapters),parameters=sum(p.numel() for p in parent.parameters()),selection=measure(parent))
    # Conditional controls; held-out questions and sources are permuted together.
    swapped=[(val_short[(i+1)%len(val_short)][0],r[1]) for i,r in enumerate(val_short)]
    emit(event='condition_control',correct=evaluate(parent,val_short),shuffled=evaluate(parent,swapped))
    # Public dev is already consumed by prior research; no claim of fresh reserve.
    test=choose(dev,100,np.random.default_rng(SEED+909));m=s.ConversationMemory();exact=0;soft=0.;answered=0
    for i,r in enumerate(test):
        _,context,q,answers,_=r;m.documents.clear();m.versions.clear();m.observe('source',context);z=m.answer(q)
        answer=''
        if z['status']=='evidence':
            src=[3]+t.encode(q).ids[:48]+[4]+t.encode(z['text']).ids[:S-52]+[5];answer=parent.generate(src,t,16);answered+=1
        exact+=int(g.norm(answer) in {g.norm(v) for v in answers});soft+=max((g.f1(answer,v) for v in answers),default=0.)
        if i<5:emit(event='qa_sample',question=q,answer=answer,gold=answers)
    emit(event='qa_test',n=len(test),exact=exact,f1=soft/len(test),answered=answered)
    for q in ('O que é água?','Como posso aprender matemática?','Qual é a capital do Brasil?'):
        emit(event='dialogue_sample',question=q,answer=parent.generate([3]+t.encode(q).ids[:S-2]+[6],t,40))

if __name__=='__main__':main()
