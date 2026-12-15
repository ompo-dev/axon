"""Static all-layer circuit catalog, not a Transformer forward pass.

Freeze 512 anchor concepts, eight memberships per vocabulary word, and
integer incidences from every QK/OV head and SwiGLU unit. Original tensors
are not needed for scoring. No layer composition, RoPE, attention softmax,
or contextual activations are reproduced. MEN is read after freezing.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen
import numpy as np
from scipy.stats import spearmanr

spec=importlib.util.spec_from_file_location('tissue',Path(__file__).with_name('audit-m1-relational-tissue.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
a=t.a
ROOT=Path('.axon-memory/m1-all-layer-digestion-v1')
K=512;D=8
REV='4e8c1d740ef859b1f03cf61032422dac93ed0c5f'
MEN='https://raw.githubusercontent.com/andrefs/punuy-datasets/'+REV+'/profiles/men3000/test.part.json'


def top(s,n=8):
    return np.sort(np.argpartition(-s,n-1,axis=-1)[...,:n],axis=-1).astype(np.uint16)


def emit(**r):print(json.dumps(r),flush=True)


def digest():
    start=time.perf_counter();seen=set()
    with a.SOURCE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.SHA
    meta,ts,base=a.inspect(a.SOURCE);assert len(ts)==310
    words,_=t.restore();rows=a.word_rows(meta['tokenizer.ggml.tokens']);rng=np.random.default_rng(591883)
    anchor_ids=np.sort(rng.choice(len(words),K,replace=False));anchors=[words[i] for i in anchor_ids]
    def mat(name,idx=None):
        seen.add(name);shape,kind,_=ts[name];assert kind==8
        return a.q8_rows(a.SOURCE,base,ts[name],list(range(shape[1])) if idx is None else idx)
    def norm(name):
        seen.add(name);shape,kind,off=ts[name];assert kind==0 and len(shape)==1
        with a.SOURCE.open('rb') as f:f.seek(base+off);r=np.frombuffer(f.read(shape[0]*4),dtype='<f4').copy()
        assert len(r)==shape[0] and np.isfinite(r).all();return r
    e=a.normalize(mat('token_embd.weight',[rows[w] for w in words]));anchor=e[anchor_ids]
    out=a.normalize(anchor*norm('output_norm.weight'))
    membership=np.concatenate([top(e[i:i+512]@anchor.T,D) for i in range(0,len(e),512)])
    counts=np.zeros((3,K,K),np.uint32);null=np.zeros_like(counts)
    head_q=[];head_o=[];mlp_s=[];mlp_d=[]
    def add(channel,src,dst):
        # Incidences retain integer counts. Null permutes output rows, not
        # degree, input counts or marginal distribution of output concepts.
        for target,dy in ((counts,dst),(null,dst[rng.permutation(len(dst))])):
            np.add.at(target[channel],(src[:,:,None],dy[:,None,:]),1)
    src=np.arange(K,dtype=np.uint16)[:,None]
    for layer in range(28):
        p=f'blk.{layer}.'
        attention=a.normalize(anchor*norm(p+'attn_norm.weight'))
        q=attention@mat(p+'attn_q.weight').T;k=attention@mat(p+'attn_k.weight').T;v=attention@mat(p+'attn_v.weight').T
        o=mat(p+'attn_output.weight');qn=norm(p+'attn_q_norm.weight');kn=norm(p+'attn_k_norm.weight')
        for h in range(16):
            sl=slice(h*128,(h+1)*128);kv=slice(h//2*128,(h//2+1)*128)
            # Angular QK at position zero and static OV on a concept. No
            # positional relation, nonlinear attention or context is used.
            qk=top(a.normalize(q[:,sl]*qn)@a.normalize(k[:,kv]*kn).T)
            ov=top(v[:,kv]@(out@o[:,sl]).T)
            head_q.append(qk);head_o.append(ov);add(0,src,qk);add(1,src,ov)
        f=a.normalize(anchor*norm(p+'ffn_norm.weight'))
        gate=f@mat(p+'ffn_gate.weight').T;up=f@mat(p+'ffn_up.weight').T
        down=mat(p+'ffn_down.weight').T
        # Static positive source preference for each gated unit; not an
        # actual hidden activation distribution in natural text.
        s=top((np.maximum(gate,0)*up).T);d=top(down@out.T)
        mlp_s.append(s);mlp_d.append(d);add(2,s,d)
        emit(event='layer',layer=layer+1,heads=len(head_q),units=(layer+1)*len(s),seconds=time.perf_counter()-start)
    assert seen==set(ts),set(ts)-seen
    assert counts.max()<65536 and null.max()<65536
    path=ROOT/'circuits.npz'
    with path.open('xb') as f:np.savez_compressed(f,anchors=anchor_ids.astype(np.uint16),memberships=membership,counts=counts.astype(np.uint16),null=null.astype(np.uint16),head_q=np.array(head_q),head_o=np.array(head_o),mlp_src=np.concatenate(mlp_s),mlp_dst=np.concatenate(mlp_d))
    emit(event='frozen',tensors=len(seen),embedding_rows=len(words),vocab_rows=ts['token_embd.weight'][0][1],anchors=K,heads=len(head_q),units=sum(len(x) for x in mlp_s),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seconds=time.perf_counter()-start)
    return words,e,membership,counts,null


def evaluate(words,e,mem,counts,null):
    path=ROOT/'men-test.json'
    if path.exists():b=path.read_bytes()
    else:
        with urlopen(MEN,timeout=30) as f:b=f.read(71790)
        with path.open('xb') as f:f.write(b)
    assert len(b)==71789 and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()=='ab2ad616e2c7c69c5842cddb112e32febd49bb40'
    raw=json.loads(b);emit(event='source',sha256=hashlib.sha256(b).hexdigest(),schema=list(raw)[:5] if isinstance(raw,dict) else list(raw[0])[:5])
    assert len(raw)==1000 and all(set(r)=={'term1','term2','value'} for r in raw)
    ids={w:i for i,w in enumerate(words)}
    matched=[(ids[r['term1'].casefold()],ids[r['term2'].casefold()],float(r['value'])) for r in raw if r['term1'].casefold() in ids and r['term2'].casefold() in ids]
    _,prior=t.restore()
    def normalized(c):
        c=c.astype(np.float64);expected=c.sum(2,keepdims=True)*c.sum(1,keepdims=True)/c.sum((1,2),keepdims=True)
        return np.log1p(c/np.maximum(expected,1e-8))
    matrices=[normalized(counts),normalized(null)]
    scores=[]
    for x,y,human in matched:
        base=len(set(prior[x])&set(prior[y]))/32
        small=len(set(mem[x])&set(mem[y]))/D
        def assoc(m):return (m[:,mem[x][:,None],mem[y]].mean((1,2))+m[:,mem[y][:,None],mem[x]].mean((1,2)))/2
        real=assoc(matrices[0]);shuffled=assoc(matrices[1])
        scores.append([human,base,small,float(e[x]@e[y]),*real,*shuffled,real.mean(),shuffled.mean(),base+real.mean(),base+shuffled.mean()])
    z=np.array(scores);names=['prior-2048','anchor-512','embedding','qk','ov','mlp','qk-null','ov-null','mlp-null','all','all-null','prior-plus-all','prior-plus-null']
    result={name:float(spearmanr(z[:,0],z[:,i+1]).statistic) for i,name in enumerate(names)}
    report=dict(covered=len(matched),total=len(raw),correlation=result)
    with (ROOT/'evaluation.json').open('x',encoding='utf8') as f:json.dump(report,f,indent=2)
    emit(event='evaluation',**report)


def main():
    if '--frozen' in sys.argv:
        path=ROOT/'circuits.npz';assert hashlib.sha256(path.read_bytes()).hexdigest()=='f2176c3f549f83b38f150edf055a47f58efac62ce8d37cb3ffd46486b9cb15a3'
        with a.SOURCE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.SHA
        meta,ts,base=a.inspect(a.SOURCE);words,_=t.restore();rows=a.word_rows(meta['tokenizer.ggml.tokens'])
        e=a.normalize(a.q8_rows(a.SOURCE,base,ts['token_embd.weight'],[rows[w] for w in words]))
        with np.load(path) as c:mem,counts,null=(c[k] for k in ('memberships','counts','null'))
    else:
        ROOT.mkdir(exist_ok=False)
        words,e,mem,counts,null=digest()
    evaluate(words,e,mem,counts,null)


if __name__=='__main__':main()
