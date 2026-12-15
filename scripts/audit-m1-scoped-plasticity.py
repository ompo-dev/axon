"""Grow a context-scoped neuronal circuit without erasing the shared substrate."""
import copy
import importlib.util
import math
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('evolution',Path(__file__).with_name('audit-m1-utterance-evolution.py'))
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
u=e.u;torch=u.torch;nn=u.nn;F=u.F;g=u.g;D=u.D
OUT=u.ROOT/'scoped-plasticity-20261214-v3';SEED=20261214


class Scoped(u.Generator):
    def develop(self):
        for p in self.parameters():p.requires_grad_(False)
        self.local_query=nn.Linear(D,D,bias=False)
        self.local_state=nn.Sequential(nn.Linear(2*D,D),nn.Tanh(),nn.Linear(D,D,bias=False))
        self.local_gate=nn.Linear(2*D,1,bias=False)
        for m in (self.local_query,self.local_state[-1],self.local_gate):nn.init.zeros_(m.weight)

    def forward(self,src,x):
        enc,mask,mean=self.encode(src)
        # Mode is an observed input marker, not a question-type or answer rule.
        scope=(src.gather(1,mask.sum(1,keepdim=True)-1)==5).unsqueeze(-1)
        if not scope.any():return super().forward(src,x)
        h,_=self.rnn(torch.cat([self.emb(x),mean[:,None,:].expand(-1,x.shape[1],-1)],-1),torch.tanh(self.init(mean)).unsqueeze(0))
        query=self.query(h)+self.local_query(h)*scope
        att=(query@enc.transpose(1,2)/math.sqrt(D)).masked_fill(~mask[:,None,:],-1e4).softmax(-1)
        both=torch.cat([h,att@enc],-1);z=torch.tanh(self.fuse(both))
        for a in self.adapters:z=z+a(z)
        z=z+self.local_state(both)*scope
        logits=F.linear(z,self.emb.weight,self.bias);gate=torch.sigmoid(self.gate(both)+self.local_gate(both)*scope).squeeze(-1)
        return logits,att,gate


def main():
    OUT.mkdir(exist_ok=False);torch.manual_seed(SEED);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    t=u.Tokenizer.from_file(str(u.ROOT/'utterances-v1/tokenizer.json'));p=Scoped(t.get_vocab_size());p.birth()
    p.load_state_dict(torch.load(u.ROOT/'utterances-v1/model.pt',map_location='cpu',weights_only=True));base=u.Generator(t.get_vocab_size());base.birth();base.load_state_dict(p.state_dict());p.develop()
    rng=np.random.default_rng(SEED);raw=g.load('train');fit=[r for r in raw if g.hash_int(r[0])%10<8];held=[r for r in raw if g.hash_int(r[0])%10>=8]
    def pick(r,n,rg):return [r[i] for i in rg.choice(len(r),min(n,len(r)),replace=False)]
    train=e.pairs(pick(fit,18000,rng),t);val=e.pairs(pick(held,500,rng),t)
    _,retention,test_dialogue=u.legacy.dialogues()
    def conv(rows):return [([3]+t.encode(q).ids[:u.S-2]+[6],t.encode(a).ids[:u.T-1]+[2]) for q,a in rows]
    ret=conv(retention);dialogue=conv(test_dialogue)
    def parity(rows):
        base.eval();p.eval()
        maxerr=0.;count=0
        with torch.no_grad():
            for i in range(0,len(rows),u.B):
                src,x,_=u.pack(rows[i:i+u.B]);a=base(src,x);b=p(src,x)
                maxerr=max(maxerr,*[float((v-w).abs().max()) for v,w in zip(a,b)]);count+=sum(v.numel() for v in a)
        return maxerr,count
    err,count=parity(val[:20]+ret);g.emit(event='birth_parity',max_error=err,values=count)
    assert err<1e-4
    before=e.qa(base,t,val[:120]);initial=e.nll(base,ret);g.emit(event='birth',qa=before,retention=initial,trainable=sum(v.numel() for v in p.parameters() if v.requires_grad))
    frozen={k:v.clone() for k,v in base.state_dict().items()}
    def verify(rows):
        assert all(torch.equal(v,p.state_dict()[k]) for k,v in frozen.items())
        err,count=parity(rows)
        assert err<1e-4,err
        assert abs(e.nll(p,rows)-e.nll(base,rows))<1e-5
        return err,count
    opt=torch.optim.AdamW([v for v in p.parameters() if v.requires_grad],lr=.003);start=time.perf_counter();best=before['f1'];winner=copy.deepcopy(p.state_dict());accepted=0
    for step in range(800):
        rows=[train[int(rng.integers(len(train)))] for _ in range(u.B)];src,x,y=u.pack(rows);p.train();loss=e.objective(p,src,x,y,True)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(p.parameters(),1.);opt.step()
        if (step+1)%200==0:
            qa=e.qa(p,t,val[:120]);err,count=verify(ret)
            accepted+=qa['f1']>best
            if qa['f1']>best:best=qa['f1'];winner=copy.deepcopy(p.state_dict())
            g.emit(event='generation',step=step+1,qa=qa,retention_error=err,retention_values=count,seconds=time.perf_counter()-start)
    p.load_state_dict(winner);err,count=verify(ret+dialogue);torch.save(p.state_dict(),OUT/'model.pt')
    g.emit(event='selected',qa=e.qa(p,t,val[:120]),retention=e.nll(p,ret),retention_error=err,retention_values=count,accepted=accepted,parameters=sum(v.numel() for v in p.parameters()))
    dev=pick(g.load('dev'),100,np.random.default_rng(20261211+909));m=u.s.ConversationMemory();rows=[]
    for r in dev:
        m.documents.clear();m.versions.clear();m.observe('source',r[1]);z=m.answer(r[2]);rows.append((r,e.source(t,r[2],z['text']) if z['status']=='evidence' else None))
    for name,model in [('parent',base),('scoped',p)]:
        exact=0;soft=0.;repeated=0;answered=0;examples=[]
        for r,src in rows:
            a=e.decode(model,t,src,beam=1) if src else '';w=g.norm(a);answered+=bool(w);exact+=int(w in {g.norm(v) for v in r[3]});soft+=max(g.f1(a,v) for v in r[3]);repeated+=int(len(w)>=4 and len(set(zip(w,w[1:],w[2:])))<len(w)-2)
            if len(examples)<3:examples.append(dict(question=r[2],answer=a,reference=r[3]))
        g.emit(event='dev',name=name,n=len(rows),exact=exact,f1=soft/len(rows),repeated=repeated,answered=answered,examples=examples)

if __name__=='__main__':main()
