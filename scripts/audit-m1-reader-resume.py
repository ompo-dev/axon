"""Continue the learned reader on new experiences and a fresh domain.

The original encoder and weights are inherited, not reconstructed from hashes.
Pira test is used once after selection; never supplies training or ranking labels.
"""
import copy
import csv
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from urllib.request import urlopen
import numpy as np

spec=importlib.util.spec_from_file_location('aligned',Path(__file__).with_name('audit-m1-aligned-neurons.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
g=a.g;torch=a.torch;ROOT=a.ROOT;OUT=ROOT/'aligned-resume-20261214'
SEED=20261214
PIRA_SHA='29013cdc302139e18f0610d549321b203b1cb01bf901e90f796a24bb58d78841'

def pira_rows():
    p=ROOT/'pira-test.csv'
    if not p.exists():
        url='https://raw.githubusercontent.com/C4AI/Pira/4666d88f1ecec8c3662de3ffaa0d313d924529c2/Data/test.csv'
        with urlopen(url,timeout=30) as response:data=response.read(926708)
        assert len(data)==926707 and hashlib.sha256(data).hexdigest()==PIRA_SHA
        with p.open('xb') as f:f.write(data)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==PIRA_SHA
    with p.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    result=[]
    for r in rows:
        q=r['question_pt_origin'].strip();c=r['abstract_translated_pt'].strip();answer=r['answer_pt_origin'].strip()
        if q and c and answer and g.norm(answer):
            result.append((r['eid_article_scopus'] or r['id_qa'],c,q,tuple(dict.fromkeys(v.strip() for v in (answer,r['answer_pt_validate']) if v.strip())),r['id_qa']))
    g.emit(event='pira_source',rows=len(rows),eligible=len(result),sha256=PIRA_SHA,revision='4666d88f1ecec8c3662de3ffaa0d313d924529c2')
    return result

def main():
    OUT.mkdir(exist_ok=False);torch.manual_seed(SEED);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    device=torch.device('cpu');rng=np.random.default_rng(SEED);raw=g.load('train')
    fit=[r for r in raw if g.hash_int(r[0])%10<8];held=[r for r in raw if g.hash_int(r[0])%10>=8]
    oldrng=np.random.default_rng(a.SEED);old=oldrng.choice(len(fit),14000,replace=False);valid=oldrng.choice(len(held),500,replace=False)
    oldids={(fit[i][1],fit[i][2].strip().casefold()) for i in old};remaining=[r for r in fit if (r[1],r[2].strip().casefold()) not in oldids]
    config=json.loads((ROOT/'aligned-v1/encoder.json').read_text(encoding='utf-8'));encoder=a.Encoder.__new__(a.Encoder);encoder.vocab=config['vocab'];encoder.idf=config['idf']
    parent=a.Reader(len(encoder.vocab)+2)
    for _ in range(config['adapters']):parent.birth(32)
    parent.load_state_dict(torch.load(ROOT/'aligned-v1/gen2.pt',map_location='cpu',weights_only=True));parent.eval()
    def prepare(rows):return [p for r in rows if (p:=encoder.row(r)) is not None]
    sel=prepare([held[i] for i in valid]);assert len(sel)==500
    retention=sel[:125];selection=sel[125:]
    # New question/document pairs, with bounded replay from the old campaign.
    fresh=prepare([remaining[i] for i in rng.choice(len(remaining),12000,replace=False)]);fresh=[r for r in fresh if r[4]]
    replay=prepare([fit[i] for i in rng.choice(old,2000,replace=False)]);replay=[r for r in replay if r[4]]
    reference=copy.deepcopy(parent);best=a.score_rows(parent,selection,device)['f1'];floor=a.score_rows(parent,retention,device)['f1']
    g.emit(event='baseline',fresh=len(fresh),replay=len(replay),selection=a.score_rows(parent,selection,device),retention=a.score_rows(parent,retention,device))
    for gen,chunk in enumerate(np.array_split(np.arange(len(fresh)),3)):
        pool=[fresh[i] for i in chunk]+replay;choices=[]
        for grow in (False,True):
            child=copy.deepcopy(parent)
            if grow:
                child.birth(32);c,q,f,_=a.batch(sel[:4],device)
                with torch.no_grad():assert (child(c,q,f)-parent(c,q,f)).abs().max().item()<1e-4
            start=time.perf_counter();a.train(child,pool,device,SEED+gen,200,encoder.idf)
            v=a.score_rows(child,selection,device);r=a.score_rows(child,retention,device);ok=v['f1']>best+.0005 and r['f1']>=floor-.015
            g.emit(event='candidate',generation=gen,grow=grow,selection=v,retention=r,admissible=ok,seconds=time.perf_counter()-start)
            if ok:choices.append((v['f1'],not grow,r['f1'],child))
        if choices:
            best,_,old,parent=max(choices,key=lambda z:(z[0],z[1]));floor=max(floor,old)
        torch.save(parent.state_dict(),OUT/f'gen{gen}.pt')
        g.emit(event='generation',generation=gen,admitted=bool(choices),adapters=len(parent.adapters),selection=best,retention_floor=floor)
    with (OUT/'encoder.json').open('x',encoding='utf-8') as f:json.dump(dict(vocab=encoder.vocab,idf=encoder.idf,adapters=len(parent.adapters)),f,ensure_ascii=False)
    dev=g.load('dev');test_rng=np.random.default_rng(a.SEED+909);squad=prepare([dev[i] for i in test_rng.choice(len(dev),1000,replace=False)])
    lari=prepare(a.lari_rows());pira=prepare(pira_rows())
    for name,model in [('parent',reference),('descendant',parent)]:
        for corpus,rows in [('squad',squad),('lari',lari),('pira',pira)]:
            g.emit(event='evaluation',model=name,corpus=corpus,parameters=sum(p.numel() for p in model.parameters()),result=a.score_rows(model,rows,device))

if __name__=='__main__':main()
