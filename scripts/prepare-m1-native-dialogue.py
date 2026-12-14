"""Prepare disjoint native neural ranker experiences from checked corpora."""
import importlib.util
import json
from pathlib import Path
import csv
import hashlib
import sys
import numpy as np

HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('sentences',HERE/'audit-m1-semantic-sentences.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);g=s.g
OUT=g.ROOT/'native-v1'
SEED=20261211

def prepare(row):
    ss,y=s.evidence(row)
    if not ss or len(ss)>128 or len(row[2].encode())>2048 or any(len(v.encode())>16384 for v in ss):
        raise ValueError('source exceeds native benchmark limits')
    return dict(question=row[2],candidates=ss,relevant=np.flatnonzero(y).tolist())

def save(name,rows,train=False):
    count=oracle=0
    with (OUT/(name+'.jsonl')).open('x',encoding='utf-8',newline='\n') as f:
        for r in rows:
            e=prepare(r)
            if train and not 0<len(e['relevant'])<len(e['candidates']):continue
            count+=1;oracle+=bool(e['relevant']);f.write(json.dumps(e,ensure_ascii=False)+'\n')
    g.emit(event='native_dataset',name=name,rows=count,oracle=oracle)

def main():
    OUT.mkdir(exist_ok=False);rng=np.random.default_rng(SEED);raw=g.load('train');dev=g.load('dev')
    fit=[r for r in raw if g.hash_int(r[0])%10<8];sel=[r for r in raw if g.hash_int(r[0])%10>=8]
    assert not {r[0] for r in fit}&{r[0] for r in sel}
    def choose(r,n,rg):return [r[i] for i in rg.choice(len(r),n,replace=False)]
    fit=choose(fit,12000,rng);sel=choose(sel,500,rng)
    save('train',fit,True);save('retention',sel[:125]);save('validation',sel[125:]);save('squad',choose(dev,1000,np.random.default_rng(SEED+909)))
    path=g.ROOT/'lari.csv';assert hashlib.sha256(path.read_bytes()).hexdigest()=='9a3a5b1ae2ccf3b96ed88f72c0536e568047b849aae43f2454fdfd6e28947bd5'
    with path.open(encoding='utf-8-sig',newline='') as f:
        lari=[(r['capitulo'],r['contexto'],r['pergunta'],(r['resposta'],),str(i)) for i,r in enumerate(csv.DictReader(f)) if r['pergunta'] and r['contexto'] and r['resposta']]
    save('lari',lari)

def resume():
    global OUT
    OUT=g.ROOT/'native-v2';OUT.mkdir(exist_ok=False)
    raw=g.load('train');fit=[r for r in raw if g.hash_int(r[0])%10<8]
    previous=np.random.default_rng(SEED).choice(len(fit),12000,replace=False)
    def identity(r):return (r[1],r[2].strip().casefold())
    excluded={identity(fit[i]) for i in previous}
    remaining=[r for r in fit if identity(r) not in excluded]
    rng=np.random.default_rng(20261214);fresh=[remaining[i] for i in rng.choice(len(remaining),12000,replace=False)]
    assert not excluded.intersection(map(identity,fresh))
    save('train',fresh,True)

if __name__=='__main__':
    if sys.argv[1:]==['--resume']:resume()
    else:main()
