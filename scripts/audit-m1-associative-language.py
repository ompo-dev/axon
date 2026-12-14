"""Learn paraphrase associations and retrieve verified prior utterances.

Pira training/validation/test are fixed splits. Answer lookup is not generation.
The bank is populated with test original questions only at evaluation time;
their paraphrases are queries. No test paraphrase trains weights or thresholds.
"""
import csv
import hashlib
import importlib.util
import json
import re
import time
from collections import Counter
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('interactive',Path(__file__).with_name('audit-m1-interactive-language.py'))
i=importlib.util.module_from_spec(spec);spec.loader.exec_module(i)
torch=i.torch;nn=torch.nn;F=torch.nn.functional;g=i.g;ROOT=i.ROOT;OUT=ROOT/'associative-language-20261214';SEED=20261214
from axon_associative_runtime import BINS,DIM,features,encode,lexical
SOURCES={'train':'36bc8fb17aab4d69a94dbf15d92f8e737a40462221ebff0af985f070039cf623','validation':'f6cf524ce76572086a7a540810326a69d0fa633a236191eb309342893304ef24','test':'29013cdc302139e18f0610d549321b203b1cb01bf901e90f796a24bb58d78841'}

def load(split):
    p=ROOT/f'pira-{split}.csv';assert hashlib.sha256(p.read_bytes()).hexdigest()==SOURCES[split]
    with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    return [r for r in rows if r['question_pt_origin'].strip() and r['question_pt_paraphase'].strip() and r['answer_pt_origin'].strip()]



def pack(rows):
    offsets=np.cumsum([0]+[len(k) for k,v in rows[:-1]]);return torch.from_numpy(np.concatenate([k for k,v in rows])),torch.from_numpy(offsets),torch.from_numpy(np.concatenate([v for k,v in rows]))

class Encoder(nn.Module):
    def __init__(self):super().__init__();self.emb=nn.EmbeddingBag(BINS,DIM,mode='sum');self.out=nn.Linear(DIM,DIM,bias=False)
    def forward(self,rows):
        keys,offsets,weight=pack(rows);return F.normalize(self.out(self.emb(keys,offsets,per_sample_weights=weight)),dim=-1)


@torch.no_grad()
def neural(model,rows):return torch.cat([model(rows[j:j+128]) for j in range(0,len(rows),128)]).numpy()

def prepare(rows,idf):
    return encode([r['question_pt_origin'] for r in rows],idf),encode([r['question_pt_paraphase'] for r in rows],idf)

def ranks(score):
    # All original questions compete; same-label duplicate strings are rare,
    # but this intentionally strict identity metric counts them as errors.
    order=np.argsort(-score,axis=1,kind='stable');rank=(order==np.arange(len(order))[:,None]).argmax(1)+1
    return dict(n=len(rank),top1=int((rank==1).sum()),top5=int((rank<=5).sum()),mrr=float((1/rank).mean()))

def main():
    OUT.mkdir(exist_ok=False);torch.manual_seed(SEED);torch.set_num_threads(2);torch.set_num_interop_threads(1);rng=np.random.default_rng(SEED)
    train,val,test=[load(v) for v in ('train','validation','test')];g.emit(event='data',train=len(train),validation=len(val),test=len(test),source_sha=SOURCES)
    df=np.zeros(BINS,np.int32);texts=[r[k] for r in train for k in ('question_pt_origin','question_pt_paraphase')]
    for text in texts:df[list(features(text))]+=1
    idf=(1+np.log((1+len(texts))/(1+df))).astype(np.float32);x,y=prepare(train,idf);vx,vy=prepare(val,idf);tx,ty=prepare(test,idf)
    lv=(lexical(vy)@lexical(vx).T).toarray();lt=(lexical(ty)@lexical(tx).T).toarray();g.emit(event='baseline',validation=ranks(lv),test=ranks(lt))
    model=Encoder();opt=torch.optim.AdamW(model.parameters(),lr=.006);best=ranks(lv)['mrr'];winner=None;chosen_mix=0.;t=time.perf_counter()
    # Human paraphrases and separately labeled automatic paraphrases from fit only.
    aug=[encode([r.get(k,'') or r['question_pt_paraphase'] for r in train],idf) for k in ('question_AUT_PT_1','question_AUT_PT_2')]
    for step in range(500):
        ids=rng.choice(len(train),48,replace=False);z=y if step%3==0 else aug[step%3-1];a=model([x[j] for j in ids]);b=model([z[j] for j in ids]);sim=a@b.T/.08;labels=torch.arange(len(ids));loss=(F.cross_entropy(sim,labels)+F.cross_entropy(sim.T,labels))/2
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if (step+1)%100==0:
            model.eval();nv=neural(model,vy)@neural(model,vx).T;options=[(ranks((1-k)*lv+k*nv)['mrr'],k) for k in (.2,.4,.6,.8,1.)];score,mix=max(options)
            if score>best:best=score;winner={k:v.detach().clone() for k,v in model.state_dict().items()};chosen_mix=mix
            g.emit(event='generation',step=step+1,mrr=score,mix=mix,seconds=time.perf_counter()-t,admitted=winner is not None and score==best);model.train()
    if winner is not None:model.load_state_dict(winner)
    model.eval();nv=neural(model,vy)@neural(model,vx).T;nt=neural(model,ty)@neural(model,tx).T;sv=(1-chosen_mix)*lv+chosen_mix*nv;st=(1-chosen_mix)*lt+chosen_mix*nt
    # Select threshold from validation correct retrieval only; no test calibration.
    ok=sv.argmax(1)==np.arange(len(val));threshold=float(np.quantile(sv.max(1)[ok],.10)) if ok.any() else 1.;accept=st.max(1)>=threshold;correct=st.argmax(1)==np.arange(len(test));
    g.emit(event='final',mix=chosen_mix,validation=ranks(sv),test=ranks(st),neural_test=ranks(nt),threshold=threshold,accepted=int(accept.sum()),correct_accepted=int((accept&correct).sum()),parameters=sum(p.numel() for p in model.parameters()))
    # Out-of-domain questions from Aya's official test, not used in selection.
    _,_,aya=i.data();outside=encode([q for q,a in aya],idf);out=(1-chosen_mix)*(lexical(outside)@lexical(tx).T).toarray()+chosen_mix*(neural(model,outside)@neural(model,tx).T)
    g.emit(event='unrelated',n=len(aya),abstained=int((out.max(1)<threshold).sum()))
    torch.save(model.state_dict(),OUT/'encoder.pt');np.savez(OUT/'calibration.npz',idf=idf,mix=chosen_mix,threshold=threshold)
    # Store the demonstration bank separately; never claim text was generated.
    with (OUT/'bank.json').open('x',encoding='utf-8') as f:json.dump([dict(question=r['question_pt_origin'],answer=r['answer_pt_origin'],source=r['id_qa']) for r in test],f,ensure_ascii=False)
    for j in np.flatnonzero(accept&correct)[:3]:g.emit(event='sample',question=test[j]['question_pt_paraphase'],answer=test[j]['answer_pt_origin'],source=test[j]['id_qa'])

if __name__=='__main__':main()
