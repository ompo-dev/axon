"""Convert pretrained weights into discrete candidate concept relations.

No teacher execution, generation, supervision, gradients or retained vectors.
The GGUF vocabulary is used only to attach names during ingestion.
These are static weight-space hypotheses, not verified facts or a full
mechanistic interpretation of a contextual Transformer.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from urllib.request import urlopen
import numpy as np
from scipy.stats import spearmanr

spec=importlib.util.spec_from_file_location('weights',Path(__file__).with_name('audit-m1-weight-assimilation.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
OUT=Path('.axon-memory/m1-weight-digestion-20261214')
REV='37f90ec121eb7cd401448a947e80953e0c53ccdc'
ROOT=f'https://raw.githubusercontent.com/piskvorky/gensim/{REV}/gensim/test/test_data/'
K=8192
HASHES={'simlex999.txt':'d5e0501971478a511430ee880bd0121e94ac701ba86d90544d83e6d2ba3db05d','wordsim353.tsv':'f92a022fc2537793a15bc3a8c162ebcd74990e033a228bb6388cb71e4c0b1e1d'}

def emit(**v):print(json.dumps(v),flush=True)

def fetch(name,size):
    p=OUT/name
    if not p.exists():
        with urlopen(ROOT+name,timeout=30) as r:b=r.read(size+1)
        assert len(b)==size and hashlib.sha256(b).hexdigest()==HASHES[name]
        with p.open('xb') as f:f.write(b)
    b=p.read_bytes();assert len(b)==size and hashlib.sha256(b).hexdigest()==HASHES[name];emit(event='benchmark_source',name=name,sha256=hashlib.sha256(b).hexdigest())
    return b.decode('utf-8')

def top(x,k):
    j=np.argpartition(-x,k-1,axis=-1)[...,:k]
    return np.take_along_axis(j,np.argsort(-np.take_along_axis(x,j,axis=-1),axis=-1),axis=-1)

def neighbors(e):
    out=np.empty((len(e),12),np.uint16)
    for start in range(0,len(e),128):
        s=e[start:start+128]@e.T
        s[np.arange(len(s)),np.arange(start,start+len(s))]=-np.inf
        out[start:start+len(s)]=top(s,12)
    return out

def concepts(e,tensors,base,rng,shuffled=False):
    # Stratified subset of MLP units, fixed before reading benchmark labels.
    # Gate/up input preferences and down-column output preferences are mapped
    # to word sets. All numerical teacher weights disappear from the result.
    groups=[]
    for layer in (0,7,14,21,27):
        prefix=f'blk.{layer}.ffn_';ids=sorted(rng.choice(3072,128,replace=False).tolist())
        gate=a.q8_rows(a.SOURCE,base,tensors[prefix+'gate.weight'],ids)
        up=a.q8_rows(a.SOURCE,base,tensors[prefix+'up.weight'],ids)
        down=a.q8_rows(a.SOURCE,base,tensors[prefix+'down.weight'],list(range(1024)))[:,ids].T
        if shuffled:down=down[np.random.default_rng(20261214+layer).permutation(len(ids))]
        g=e@a.normalize(gate).T;u=e@a.normalize(up).T
        # Positive gate/up alignment is an approximate static probe; not a
        # contextual activation or a claim that a neuron encodes a proposition.
        scores=(np.maximum(g,0)*u).T
        values=a.normalize(down)@e.T
        src=top(scores,8);dst=top(values,8)
        for x,y in zip(src,dst):groups.append([x.tolist(),y.tolist()])
    return groups

def associations(n,groups):
    memberships=[set() for _ in range(n)]
    directed=[set() for _ in range(n)]
    for j,(src,dst) in enumerate(groups):
        for i in set(src+dst):memberships[i].add(j)
        for i in src:directed[i].update(dst)
    return memberships,directed

def jac(x,y):
    return len(x&y)/max(1,len(x|y))

def main():
    OUT.mkdir(exist_ok=True);start=time.perf_counter()
    with a.SOURCE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a.SHA
    meta,tensors,base=a.inspect(a.SOURCE);rows=a.word_rows(meta['tokenizer.ggml.tokens'])
    words=sorted(rows,key=rows.get)[:K];e=a.normalize(a.q8_rows(a.SOURCE,base,tensors['token_embd.weight'],[rows[w] for w in words]))
    graph=neighbors(e)
    rng=np.random.default_rng(20261214);groups=concepts(e,tensors,base,rng)
    null=concepts(e,tensors,base,np.random.default_rng(20261214),True)
    # Snapshot the discrete representation before loading benchmark labels.
    # The stored artifact contains no teacher vector, tensor or float.
    out=OUT/'digested.json';snapshot=dict(source_sha=a.SHA,words=words,neighbors=graph.tolist(),groups=groups)
    payload=json.dumps(snapshot,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    if out.exists():assert out.read_bytes()==payload
    else:
        with out.open('xb') as f:f.write(payload)
    emit(event='digestion',words=len(words),edges=int(graph.size),groups=len(groups),source_layers=5,source_neurons=640,artifact_bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),seconds=time.perf_counter()-start)
    # Independent human lexical judgments, not teacher output.
    sim=fetch('simlex999.txt',18126);ws=fetch('wordsim353.tsv',7186)
    def pairs(data):
        return [(x,y,float(s)) for line in data.splitlines() if line.strip() and not line.startswith('#') for x,y,s in [line.split('\t')]]
    sets=[('simlex',pairs(sim)),('wordsim',pairs(ws))]
    index={w:i for i,w in enumerate(words)}
    # Hold exact embedding geometry for diagnostic comparison only. Delete it
    # before evaluating the restored discrete artifact.
    raw={name:[float(e[index[x.casefold()]]@e[index[y.casefold()]]) for x,y,_ in pairs if x.casefold() in index and y.casefold() in index] for name,pairs in sets}
    del e,graph,groups,snapshot
    saved=json.loads(out.read_text(encoding='utf-8'));graph=[set(x) for x in saved['neighbors']]
    member,relations=associations(len(words),saved['groups']);nm,nr=associations(len(words),null)
    random_order=np.random.default_rng(7).permutation(len(words));shuffled=[set(int(random_order[v]) for v in graph[j]) for j in np.argsort(random_order)]
    for name,pairs in sets:
        matched=[(index[x.casefold()],index[y.casefold()],s) for x,y,s in pairs if x.casefold() in index and y.casefold() in index]
        scores=[s for _,_,s in matched];values={'embedding_reference':raw[name],'digested_neighbors':[],'shuffled_neighbors':[],'spelling':[],'mlp_groups':[],'mlp_shuffled_output':[],'mlp_relations':[],'mlp_shuffled_relations':[]}
        for i,j,_ in matched:
            values['digested_neighbors'].append(jac(graph[i],graph[j])+float(j in graph[i])+float(i in graph[j]))
            values['shuffled_neighbors'].append(jac(shuffled[i],shuffled[j])+float(j in shuffled[i])+float(i in shuffled[j]))
            values['spelling'].append(jac(a.fields(words[i]),a.fields(words[j])))
            values['mlp_groups'].append(jac(member[i],member[j]));values['mlp_shuffled_output'].append(jac(nm[i],nm[j]))
            values['mlp_relations'].append(jac(relations[i],relations[j])+float(j in relations[i])+float(i in relations[j]))
            values['mlp_shuffled_relations'].append(jac(nr[i],nr[j])+float(j in nr[i])+float(i in nr[j]))
        for method,v in values.items():
            rho=float(spearmanr(scores,v).statistic) if len(set(v))>1 else None
            emit(event='test',benchmark=name,method=method,total=len(pairs),covered=len(matched),nonzero=sum(x!=0 for x in v),spearman=rho)
    for word in ('computer','water','music','love','dog','cat','ocean','physics','brazil','portugal'):
        if word in index:emit(event='example',word=word,neighbors=[words[j] for j in saved['neighbors'][index[word]]])
    emit(event='completed',seconds=time.perf_counter()-start)

if __name__=='__main__':main()
