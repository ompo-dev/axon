"""Test whether static Qwen-derived angular tissue improves forward transfer.

Select feature family using only teacher geometry on a held-out subset of
TRAIN strings. SICK test and STS12 have already been consumed: diagnostic
only. No human similarity labels are used for training or selection.
"""
import hashlib,importlib.util,json,re,struct,time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
s=importlib.util.spec_from_file_location('transfer',Path(__file__).with_name('audit-m1-contextual-assimilation.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT

def tissue():
    path=Path('.axon-memory/m1-angular-digestion-v1/semantic.axsg');b=path.read_bytes();assert hashlib.sha256(b).hexdigest()=='f8bd8e234e6563599db92d977179c23521251be8cba0fb93bf83c03c6b6c0487';n=struct.unpack_from('<H',b,40)[0];i=42;out={}
    for _ in range(n):
        k=b[i];i+=1;w=b[i:i+k].decode();i+=k;v=np.unpackbits(np.frombuffer(b[i:i+64],dtype=np.uint8),bitorder='little').astype(np.float32)*2-1;i+=64;out[w]=v
    assert i==len(b);return out

def features(text,bank):
    words=re.findall(r'[a-z]+',text.lower());zero=np.zeros(512,np.float32);x=np.stack([bank.get(w,zero) for w in words]) if words else zero[None,:];mid=(len(x)+1)//2
    def unit(v):return v/max(float(np.linalg.norm(v)),1.)
    return unit(x.sum(0)),np.concatenate([unit(x[:mid].sum(0)),unit(x[mid:].sum(0)),unit((x[:-1]*x[1:]).sum(0))])/np.sqrt(3)

def design(texts,bank):
    lexical=np.stack([a.feature(s) for s in texts]);static,ordered=map(np.stack,zip(*(features(s,bank) for s in texts)))
    return {'hashed':lexical,'angular':static,'ordered':ordered,'hybrid':np.concatenate([lexical,static,ordered],axis=1)/np.sqrt(3)}

def fit(x,v,n):
    centered=v-v[:n].mean(0);_,_,vh=np.linalg.svd(centered[:n],full_matrices=False);target=centered@vh[:64].T;gram=x[:n]@x[:n].T;gram.flat[::n+1]+=.5;w=x[:n].T@np.linalg.solve(gram,target[:n]);return w,target

def corr(x,y):return float(spearmanr(x,y).statistic)
def cos(z,i,j):z=a.norm(z);return (z[i]*z[j]).sum(1)

def main():
    path=ROOT/'hybrid-diagnostic.json';assert not path.exists();train,test,pairs=a.rows();n=len(train);v=a.teacher(train+test);bank=tissue();data=design(train+test,bank);dev=n-256;rng=np.random.default_rng(438192);i=rng.integers(dev,n,2048);j=rng.integers(dev,n,2048);keep=i!=j;i=i[keep];j=j[keep];scores=[]
    for mode,x in data.items():
        w,t=fit(x,v,dev);pred=x@w;score=dict(mode=mode,teacher_pair_correlation=corr(cos(pred,i,j),cos(t,i,j)),alignment=float((a.norm(pred[dev:n])*a.norm(t[dev:n])).sum(1).mean()));scores.append(score);print(json.dumps(score),flush=True)
    chosen=max(scores,key=lambda r:r['teacher_pair_correlation'])['mode'];print('chosen',chosen,flush=True)
    ids={s:n+i for i,s in enumerate(test)};i=np.array([ids[r['sentence_A']] for r in pairs]);j=np.array([ids[r['sentence_B']] for r in pairs]);gold=np.array([float(r['relatedness_score']) for r in pairs]);ext=json.loads((ROOT/'external-sts12.json').read_bytes())['records'];texts=sorted({r[k] for r in ext for k in ('a','b')});ext_ids={s:i for i,s in enumerate(texts)};ei=np.array([ext_ids[r['a']] for r in ext]);ej=np.array([ext_ids[r['b']] for r in ext]);egold=np.array([r['gold'] for r in ext]);ex=design(texts,bank);results=[]
    for mode in dict.fromkeys(['hashed',chosen]):
        x=data[mode];w,t=fit(x,v,n);scale=float(np.max(np.abs(w))/127);q=np.rint(w/scale).clip(-127,127).astype(np.int8);w=q.astype(np.float32)*scale;pred=x@w;res=dict(mode=mode,student_teacher=corr(cos(pred,i,j),cos(t,i,j)),student_gold=corr(cos(pred,i,j),gold),external_gold=corr(cos(ex[mode]@w,ei,ej),egold),weight_bytes=q.size);results.append(res);print(json.dumps(res),flush=True)
    report=dict(calibration=scores,chosen=chosen,results=results,external_static=corr(cos(ex['angular'],ei,ej),egold),external_lexical=corr(cos(ex['hashed'],ei,ej),egold));print(json.dumps(report),flush=True)
    with path.open('x',encoding='utf8') as f:json.dump(report,f,separators=(',',':'))
    print('sha256',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
