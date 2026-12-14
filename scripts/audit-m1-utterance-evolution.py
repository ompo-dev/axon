"""Matched continuation versus coverage/copy alignment of the existing lineage.

No new pretrained model. Held titles select descendants; official dev is diagnostic.
"""
import copy
import importlib.util
import math
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('utterances',Path(__file__).with_name('audit-m1-neural-utterances.py'))
u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
torch=u.torch;g=u.g;F=u.F;SEED=20261214
ROOT=u.ROOT;OUT=ROOT/'utterance-evolution-20261214'


def source(t,q,e):return [3]+t.encode(q).ids[:48]+[4]+t.encode(' '+e).ids[:u.S-52]+[5]


def pairs(rows,t):
    result=[]
    for r in rows:
        ss,y=u.s.evidence(r)
        if not y.any():continue
        e=ss[int(np.flatnonzero(y)[0])];a=r[3][0];src=source(t,r[2],e)
        # Byte-level BPE includes preceding whitespace. Prefer the source's
        # actual tokenization when the answer is an exact contiguous subsequence.
        options=[t.encode(' '+a).ids,t.encode(a).ids]
        ids=next((v for v in options if v and any(src[i:i+len(v)]==v for i in range(len(src)-len(v)+1))),options[0])
        if ids and len(ids)<u.T:result.append((src,ids+[2]))
    return result


def objective(m,src,x,y,coverage):
    z,att,gate=m(src,x);mask=y!=0
    p=z.softmax(-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)
    match=src[:,None,:]==y[:,:,None];copy_p=(att*match).sum(-1)
    p=(gate*p+(1-gate)*copy_p).clamp_min(1e-9)
    loss=-(p.log()*mask).sum()/mask.sum().clamp_min(1)
    if coverage:
        # Coverage over decoder steps, ignoring padding and structural markers.
        eligible=(src>=len(u.SPECIAL))[:,None,:]
        a=att*eligible*mask.unsqueeze(-1);past=a.cumsum(1)-a
        repeat=torch.minimum(a,past).sum(-1)
        supported=match.any(-1)&(y>=len(u.SPECIAL))&mask
        alignment=-(copy_p.clamp_min(1e-9).log()*supported).sum()/supported.sum().clamp_min(1)
        loss=loss+.15*(repeat*mask).sum()/mask.sum().clamp_min(1)+.25*alignment
    return loss


@torch.no_grad()
def decode(m,t,src,beam=1,limit=24):
    m.eval();base=torch.tensor([src]);active=[([],0.)];finished=[]
    for _ in range(limit):
        x=torch.tensor([[1]+a for a,_ in active]);batch=base.expand(len(active),-1)
        z,a,p=m(batch,x);prob=z[:,-1].softmax(-1)*p[:,-1,None]
        prob.scatter_add_(1,batch,a[:,-1]*(1-p[:,-1,None]));prob[:,:2]=0;prob[:,3:len(u.SPECIAL)]=0
        best=torch.topk(prob,beam,dim=1);next_active=[]
        for i,(seq,score) in enumerate(active):
            for v,k in zip(best.values[i].tolist(),best.indices[i].tolist()):
                if v<=0:continue
                val=score+math.log(v)
                if k==2:finished.append((seq,val));continue
                next_active.append((seq+[k],val))
        if not next_active:break
        active=sorted(next_active,key=lambda z:z[1],reverse=True)[:beam]
        if beam==1 and finished:break
        if finished and max(v for _,v in finished)>=max(v for _,v in active):break
    seq=max(finished or active,key=lambda z:z[1])[0]
    return t.decode(seq).strip()


@torch.no_grad()
def nll(m,rows):
    m.eval();total=0.;n=0
    for i in range(0,len(rows),u.B):
        src,x,y=u.pack(rows[i:i+u.B]);count=int((y!=0).sum());total+=float(objective(m,src,x,y,False))*count;n+=count
    return total/max(n,1)/math.log(2)


def qa(m,t,rows,beam=1):
    exact=0;f1=0.;repeated=0;answered=0
    for src,y in rows:
        expected=t.decode(y).strip();a=decode(m,t,src,beam=beam);w=g.norm(a)
        exact+=int(w==g.norm(expected));f1+=g.f1(a,expected);answered+=bool(w)
        repeated+=int(len(w)>=4 and len(set(zip(w,w[1:],w[2:])))<len(w)-2)
    return dict(n=len(rows),exact=exact,f1=f1/len(rows),repeated=repeated,answered=answered)


def main():
    OUT.mkdir(exist_ok=False);torch.manual_seed(SEED);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    t=u.Tokenizer.from_file(str(ROOT/'utterances-v1/tokenizer.json'));p=u.Generator(t.get_vocab_size());p.birth()
    p.load_state_dict(torch.load(ROOT/'utterances-v1/model.pt',map_location='cpu',weights_only=True))
    rng=np.random.default_rng(SEED);raw=g.load('train');fit=[r for r in raw if g.hash_int(r[0])%10<8];held=[r for r in raw if g.hash_int(r[0])%10>=8]
    def pick(r,n,rg):return [r[i] for i in rg.choice(len(r),min(n,len(r)),replace=False)]
    train=pairs(pick(fit,18000,rng),t);val=pairs(pick(held,500,rng),t);assert len(val)>=120
    # Disjoint held dialogue trees from the previous campaign, used for retention.
    dialogue,retention,_=u.legacy.dialogues()
    def conv(rows):return [([3]+t.encode(q).ids[:u.S-2]+[6],t.encode(a).ids[:u.T-1]+[2]) for q,a in rows]
    replay=conv(dialogue);ret=conv(retention)
    base=dict(short=nll(p,val),dialogue=nll(p,ret),qa=qa(p,t,val[:120]));g.emit(event='parent',**base,fit=len(train))
    samples=[]
    for _ in range(600):
        rows=[train[int(rng.integers(len(train)))] for i in range(20)]+[replay[int(rng.integers(len(replay)))] for i in range(4)]
        samples.append(rows)
    candidates=[(base['qa']['f1'],base['short'],p,'parent')]
    for coverage in (False,True):
        child=copy.deepcopy(p);opt=torch.optim.AdamW(child.parameters(),lr=.0015);start=time.perf_counter();child.train()
        for i,rows in enumerate(samples):
            src,x,y=u.pack(rows);loss=objective(child,src,x,y,coverage);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(child.parameters(),1.);opt.step()
            if (i+1)%150==0:g.emit(event='progress',coverage=coverage,steps=i+1,loss=float(loss.detach()),seconds=time.perf_counter()-start)
        short=nll(child,val);dialogue=nll(child,ret);q=qa(child,t,val[:120]);ok=dialogue<=base['dialogue']+.15 and short<=base['short']+.05
        g.emit(event='candidate',coverage=coverage,short=short,dialogue=dialogue,qa=q,admissible=ok,seconds=time.perf_counter()-start)
        if ok:candidates.append((q['f1'],short,child,'coverage' if coverage else 'continuation'))
    _,_,winner,name=max(candidates,key=lambda c:(c[0],-c[1]));torch.save(winner.state_dict(),OUT/'model.pt')
    g.emit(event='selected',name=name,greedy=qa(winner,t,val[:120]),beam=qa(winner,t,val[:120],beam=4))
    # Same 100 questions and retrieval path as utterances-v1, no gold used by decoder.
    dev=pick(g.load('dev'),100,np.random.default_rng(20261211+909));m=u.s.ConversationMemory()
    records=[]
    for r in dev:
        m.documents.clear();m.versions.clear();m.observe('source',r[1]);z=m.answer(r[2]);src=source(t,r[2],z['text']) if z['status']=='evidence' else None
        records.append((r,src))
    for name,model in [('parent',p),('selected',winner)]:
        for beam in (1,4):
            exact=0;soft=0.;repeated=0;answered=0;examples=[]
            for r,src in records:
                a=decode(model,t,src,beam=beam) if src else '';w=g.norm(a);answered+=bool(w)
                exact+=int(w in {g.norm(v) for v in r[3]});soft+=max(g.f1(a,v) for v in r[3]);repeated+=int(len(w)>=4 and len(set(zip(w,w[1:],w[2:])))<len(w)-2)
                if len(examples)<3:examples.append(dict(question=r[2],answer=a,reference=r[3]))
            g.emit(event='dev',name=name,beam=beam,n=len(records),exact=exact,f1=soft/len(records),repeated=repeated,answered=answered,examples=examples)
    for question in ('O que é água?','Como posso aprender matemática?','Qual é a capital do Brasil?'):
        src=[3]+t.encode(question).ids[:u.S-2]+[6];g.emit(event='dialogue',question=question,answer=decode(winner,t,src,beam=4,limit=40))

if __name__=='__main__':main()
