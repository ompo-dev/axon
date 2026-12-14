"""Long-dialogue evidence recovery, without Qwen inference or answer labels.

LoCoMo-Conv shares the original stories and evidence with LoCoMo. Hold out
whole conversations, not random correlated questions. Use only raw turns,
speaker, session boundaries and question text. Never ingest answer, evidence,
observation summaries or rewrite explanations. Evaluate retrieval, not QA.
"""
import hashlib
import importlib.util
import json
import re
import statistics
import sys
import time
from pathlib import Path
from collections import Counter
from urllib.request import urlopen
import numpy as np
from scipy.sparse import csr_matrix

ROOT=Path('.axon-memory/m1-natural-dialogue-20261214')
SOURCES={
    'locomo.json':('https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json',2805274,'79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4'),
    'conv.json':('https://raw.githubusercontent.com/MiuLab/LoCoMo-Conv/1925e924c36e632283ea91f2212157829f4e0e45/data/locomo10_dialog.json',6928601,'d23f955e103d7cc670bda28795bfc8a08968010f7962d643d8c3380bd2511dbc')
}
spec=importlib.util.spec_from_file_location('tissue',Path(__file__).with_name('audit-m1-relational-tissue.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
STYLES={'original':('question',None),'dialog':('dialog_query','subject_speaker_name'),'implicit':('implicit_query','implicit_subject_speaker_name'),'counterfactual':('counterfactual_query','counterfactual_subject_speaker_name')}
DEV={'conv-26','conv-41','conv-43'}
MULTISCALE='--multiscale' in sys.argv
STOP=set("a an the is was were are be been being of to in on at for from by with and or but as it this that these those i me my you your he him his she her they them their we our us do does did have has had can could would should will what which when where who how why about am s t".split())

def load(name):
    url,size,sha=SOURCES[name];p=ROOT/name
    if not p.exists():
        with urlopen(url,timeout=60) as f:b=f.read(size+1)
        assert len(b)==size and hashlib.sha256(b).hexdigest()==sha
        with p.open('xb') as f:f.write(b)
    b=p.read_bytes();assert len(b)==size and hashlib.sha256(b).hexdigest()==sha
    return json.loads(b)
def emit(**r):print(json.dumps(r),flush=True)
def words(s):return [w for w in re.findall(r"[^\W_]+",s.casefold()) if w not in STOP]
def chargrams(ws):
    return Counter(g for w in ws for z in ['^'+w+'$'] for n in (3,4) for j in range(len(z)-n+1) for g in [z[j:j+n]])
def normal(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def rows_csr(rows,vocab):
    data=[];idx=[];ptr=[0]
    for r in rows:
        for k,v in sorted(r.items()):
            if k in vocab:idx.append(vocab[k]);data.append(v)
        ptr.append(len(idx))
    return csr_matrix((np.asarray(data,np.float32),idx,ptr),shape=(len(rows),len(vocab)),dtype=np.float32)
def scale(x):return x/np.maximum(x.max(axis=1,keepdims=True),1e-8)
def bm25(docs,queries):
    vocab={k:i for i,k in enumerate(sorted({k for d in docs for k in d}))};d=rows_csr(docs,vocab);q=rows_csr(queries,vocab)
    df=np.asarray((d>0).sum(0)).ravel();idf=np.log1p((len(docs)-df+.5)/(df+.5))
    lengths=np.asarray(d.sum(1)).ravel();den=1.2*(.25+.75*lengths/max(1,lengths.mean()))
    d.data=d.data*2.2/(d.data+np.repeat(den,np.diff(d.indptr)))
    q.data[:]=1
    return ((q.multiply(idf)@d.T).toarray()).astype(np.float32)
def semantic(docs,queries,membership):
    def matrix(rows):
        a=np.zeros((len(rows),2048),np.float32)
        for i,ws in enumerate(rows):
            for w,n in ws.items():
                if w in membership:a[i,membership[w]]+=min(n,2)
        return a
    d=matrix(docs);q=matrix(queries)
    idf=np.log1p((len(docs)-(d>0).sum(0)+.5)/((d>0).sum(0)+.5))
    return normal(q*np.sqrt(idf))@normal(d*np.sqrt(idf)).T
def prepare(conv):
    out=[]
    for k,v in conv.items():
        if not re.fullmatch(r'session_\d+',k):continue
        n=int(k.split('_')[1])
        for turn in v:
            out.append(dict(id=turn['dia_id'],session=n,speaker=turn['speaker'],text=turn['text'],date=conv[k+'_date_time']))
    out.sort(key=lambda r:tuple(map(int,re.findall(r'\d+',r['id']))))
    assert len({r['id'] for r in out})==len(out)
    return out
def evidence(row,ids):
    # Exclude malformed or absent gold, rather than silently weakening the
    # all-evidence criterion. Adversarial category 5 is not retrieval QA.
    if row['category']==5 or not row['evidence']:return None
    g=[]
    for e in row['evidence']:
        parts=e.split()
        if not all(re.fullmatch(r'D\d+:\d+',x) and x in ids for x in parts):return None
        g+=parts
    return set(g) or None
def rank(s):return np.argsort(-s,axis=1,kind='stable')[:,:10]
def diverse(s,similarity,penalty):
    # Maximum marginal relevance: preserve relevance while avoiding
    # repeating nearly identical evidence. One fixed top-k budget.
    n,d=s.shape;result=np.empty((n,10),np.int32);used=np.zeros((n,d),bool);redundancy=np.zeros_like(s)
    for i in range(10):
        adjusted=s-penalty*redundancy;adjusted[used]=-np.inf
        j=adjusted.argmax(1);result[:,i]=j;used[np.arange(n),j]=True
        redundancy=np.maximum(redundancy,similarity[j])
    return result
def metrics(top,qs,turns):
    n=len(qs);recall=hit=full=hit10=full10=0;chars=0
    for r,inds in zip(qs,top):
        gold=r['gold'];p={turns[i]['id'] for i in inds[:5]};p10={turns[i]['id'] for i in inds}
        recall+=len(gold&p)/len(gold);hit+=bool(gold&p);full+=gold<=p;hit10+=bool(gold&p10);full10+=gold<=p10
        chars+=sum(len(turns[i]['text']) for i in inds[:5])
    return dict(n=n,hit5=hit,all5=full,recall5_sum=recall,hit10=hit10,all10=full10,chars5=chars)
def add(a,b):
    for k,v in b.items():a[k]=a.get(k,0)+v
def scores(turns,qs,membership):
    # Speaker identity is available metadata; context is never expanded
    # across session boundaries. Dates are preserved in source records.
    d=[Counter(words(r['speaker']+' '+r['text'])) for r in turns];q=[Counter(words(r['speaker']+' '+r['text'])) for r in qs]
    b=scale(bm25(d,q));c=scale(bm25([chargrams(x) for x in d],[chargrams(x) for x in q]));s=scale(semantic(d,q,membership))
    links=np.array([i>0 and r['session']==turns[i-1]['session'] for i,r in enumerate(turns)],dtype=bool)
    def diffuse(x):
        z=x.copy();z[:,1:]=np.maximum(z[:,1:],.55*x[:,:-1]*links[1:]);z[:,:-1]=np.maximum(z[:,:-1],.55*x[:,1:]*links[1:]);return z
    result={'bm25':b,'char':c,'semantic':s}
    for name,x in [('lexical',.7*b+.3*c),('digested',.75*b+.25*s),('hybrid',.55*b+.25*c+.2*s)]:
        result[name]=x;result[name+'-context']=diffuse(x)
    if MULTISCALE:
        window=[]
        sessions={}
        for i,r in enumerate(turns):
            window.append(sum((d[j] for j in range(max(0,i-1),min(len(d),i+2)) if turns[j]['session']==r['session']),Counter()))
            sessions.setdefault(r['session'],Counter()).update(d[i])
        session_ids=sorted(sessions);index={k:i for i,k in enumerate(session_ids)}
        window_scores=scale(bm25(window,q))
        session_scores=scale(bm25([sessions[k] for k in session_ids],q))[:,[index[r['session']] for r in turns]]
        for name in ('lexical','hybrid'):
            for weight in (.15,.30):
                z=(1-weight)*result[name]+weight*(.75*window_scores+.25*session_scores)
                result[f'{name}-multi-{weight}']=z
        vocab={k:i for i,k in enumerate(sorted({k for row in d for k in row}))}
        dx=rows_csr(d,vocab);dx.data[:]=1
        lengths=np.sqrt(np.maximum(np.asarray(dx.sum(1)).ravel(),1))
        similarity=(dx@dx.T).toarray()/(lengths[:,None]*lengths[None,:])
        for name in ('lexical-context','hybrid-context','lexical-multi-0.15','hybrid-multi-0.15'):
            for penalty in (.1,.2):
                # Return ranked indices separately from scoring matrices.
                result[f'{name}-diverse-{penalty}']=diverse(result[name],similarity,penalty)
    return result
def main():
    ROOT.mkdir(exist_ok=True);start=time.perf_counter();orig=load('locomo.json');data=load('conv.json')
    assert [x['sample_id'] for x in orig]==[x['sample_id'] for x in data]
    artifact=t.ROOT/'tissue.axti';assert hashlib.sha256(artifact.read_bytes()).hexdigest()=='994a6bc21f650360c1c8074503c88b1af7b09a6424d83655dd1e0f6b03920555'
    names,mem=t.restore();membership=dict(zip(names,mem));aggregate={};cache=[];excluded=Counter()
    for o,conv in zip(orig,data):
        sid=conv['sample_id'];assert o['conversation']==conv['conversation'];turns=prepare(conv['conversation']);ids={r['id'] for r in turns}
        qs=[]
        for j,r in enumerate(conv['qa']):
            gold=evidence(r,ids)
            if gold is None:excluded['adversarial' if r['category']==5 else 'invalid_evidence']+=1;continue
            for style,(field,speaker) in STYLES.items():
                if not isinstance(r.get(field),str) or not r[field].strip():excluded['missing_'+style]+=1;continue
                qs.append(dict(index=j,style=style,text=r[field],speaker=r.get(speaker) or '',gold=gold,category=r['category']))
        ts=time.perf_counter();sc=scores(turns,qs,membership);ranked={k:(v if '-diverse-' in k else rank(v)) for k,v in sc.items()};split='dev' if sid in DEV else 'test'
        for method,ranks in ranked.items():
            for style in STYLES:
                subset=[i for i,r in enumerate(qs) if r['style']==style]
                if subset:add(aggregate.setdefault((split,method,style),{}),metrics(ranks[subset],[qs[i] for i in subset],turns))
        cache.append((sid,turns,qs,ranked))
        emit(event='conversation',id=sid,split=split,turns=len(turns),queries=len(qs),seconds=time.perf_counter()-ts)
    methods=list(cache[0][3]);selection={}
    # A single configuration for all four styles, selected ONLY using dev.
    for method in methods:
        values=[aggregate['dev',method,s] for s in STYLES];selection[method]=sum(v['recall5_sum']+v['all5'] for v in values)/sum(v['n'] for v in values)
    chosen=max(methods,key=selection.get);emit(event='selection',dev=sorted(DEV),objective='mean recall5 + all5',chosen=chosen,scores=selection)
    for (split,method,style),v in aggregate.items():emit(event='result',split=split,method=method,style=style,**v)
    records=[]
    for sid,turns,qs,ranks in cache:
        if sid in DEV:continue
        for i,r in enumerate(qs):
            records.append(dict(conversation=sid,index=r['index'],style=r['style'],gold=sorted(r['gold']),bm25=[turns[j]['id'] for j in ranks['bm25'][i]],chosen=[turns[j]['id'] for j in ranks[chosen][i]]))
    out=ROOT/('multiscale-records.json' if MULTISCALE else 'retrieval-records.json')
    with out.open('x',encoding='utf8') as f:json.dump(records,f,separators=(',',':'))
    emit(event='completed',excluded=dict(excluded),test_queries=len(records),seconds=time.perf_counter()-start,sha256=hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':main()
