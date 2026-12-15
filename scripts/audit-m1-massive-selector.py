"""Fit a proposal selector on MASSIVE development and replay frozen reserves."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

BIO = runpy.run_path(str(Path(__file__).with_name('audit-m1-massive-bio.py')))
KEYS = ('sparse', 'contextual', 'wiki')


def read(directory, name):
    return json.loads((directory/(name+'.json')).read_bytes())


def keyed(rows):
    out = {r['id']:r for r in rows}
    if len(out)!=len(rows):
        raise ValueError('duplicate ids')
    return out


def canonical_slots(candidate):
    if candidate['structure'] is None:
        return ()
    return tuple(tuple(x) for x in candidate['structure'][1])


def attributes(candidate, alternatives, train):
    origin, pred = candidate
    words = canonical_slots(pred)
    intent = pred['intent'] or '<unknown>'
    roles = tuple(role for role,_ in words)
    feat = {
        'origin='+origin:1,
        'origin+intent='+origin+' '+intent:1,
        'origin+roles='+origin+' '+' '.join(roles):1,
        'intent='+intent:1,
        'role-count':len(words),
        'words-count':sum(len(value.split()) for _,value in words),
        'longest':max((len(value.split()) for _,value in words),default=0),
        'observed-slots':sum(pair in train['values'] for pair in words),
        'observed-structure':int((intent,roles) in train['roles']),
        'seen-frame-count':np.log1p(train['frames'][intent,roles]),
    }
    for name,other in alternatives:
        other_slots = canonical_slots(other)
        feat['intent-agree='+name] = int(intent==other['intent'])
        feat['structure-agree='+name] = int(pred['structure']==other['structure'])
        feat['slots-agree='+name] = int(words==other_slots)
        feat['slots-overlap='+name] = len(set(words)&set(other_slots))
    return feat


def ingest(dirs, group):
    refs = [read(d,group+'-expected') for d in dirs]
    if refs[0]!=refs[1] or refs[1]!=refs[2]:
        raise ValueError('reference mismatch')
    tables=[]
    for i,d in enumerate(dirs):
        raw=read(d,group+'-predictions')
        tables.append(keyed(raw['candidates']['0.25'] if i==0 else raw))
    keys=keyed(refs[0]).keys()
    if any(table.keys()!=keys for table in tables):
        raise ValueError('missing prediction')
    return refs[0], [list(zip(KEYS,(table[cid] for table in tables),strict=True)) for cid in keys]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('sparse_dev',type=Path)
    parser.add_argument('sparse_reserve',type=Path)
    parser.add_argument('contextual',type=Path)
    parser.add_argument('wiki',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    raw = args.source.read_bytes()
    if sha256(raw).hexdigest()!=BIO['CONTRACT'].get(args.source.stem):
        raise ValueError('unexpected corpus')
    sources=[args.sparse_dev,args.sparse_reserve,args.contextual,args.wiki]
    stamps=[read(d,'freeze') for d in sources]
    if any(s['train']!=stamps[0]['train'] for s in stamps):
        raise ValueError('different train split')
    fit=set(stamps[0]['train'])
    frames, values = Counter(),set()
    authors = {}
    for r in map(json.loads,raw.splitlines()):
        authors[r['id']] = r['worker_id']
        if r['id'] in fit:
            intent,tags=BIO['annotation'](r)
            spans=BIO['extract'](BIO['canonical'](r['utt']).split(),tags)
            values.update(map(tuple,spans))
            frames[intent,tuple(role for role,_ in spans)]+=1
    train=dict(frames=frames,roles=frames.keys(),values=values)
    ref, items=ingest([args.sparse_dev,args.contextual,args.wiki],'development')
    args.out.mkdir()
    frozen=[]
    for group in ('development','worker','original-test'):
        dirs=[args.sparse_dev if group=='development' else args.sparse_reserve,args.contextual,args.wiki]
        frozen.append({key:sha256((d/(group+'-predictions.json')).read_bytes()).hexdigest()
                        for key,d in zip(KEYS,dirs,strict=True)})
    BIO['save'](args.out,'freeze',dict(corpus=sha256(raw).hexdigest(),sources=frozen,
                                     training=[r['id'] for r in ref],
                                     selector=sha256(Path(__file__).read_bytes()).hexdigest(),
                                     controls=KEYS,study='retrospective on consumed MASSIVE splits'))
    training_x,training_y=[],[]
    for gold,cases in zip(ref,items,strict=True):
        if len({json.dumps(p['structure']) for _,p in cases})<2:
            continue
        for c in cases:
            training_x.append(attributes(c,cases,train))
            training_y.append(int(c[1]['structure']==gold['structure']))
    vectorizer=DictVectorizer()
    classifier=LogisticRegression(C=.5,max_iter=300).fit(vectorizer.fit_transform(training_x),training_y)
    by_author = {}
    for group in ('worker','original-test'):
        gold,cases=ingest([args.sparse_reserve,args.contextual,args.wiki],group)
        scores=classifier.predict_proba(vectorizer.transform(
            [attributes(c,opts,train) for opts in cases for c in opts]))[:,1].reshape(-1,len(KEYS))
        outputs=[opts[int(np.argmax(est))][1] for opts,est in zip(cases,scores,strict=True)]
        native=BIO['score'](gold,outputs,train)
        for expected,selected,options in zip(gold,outputs,cases,strict=True):
            counts = by_author.setdefault(authors[expected['id']],[0,0,0])
            counts[0] += expected['structure']==options[0][1]['structure']
            counts[1] += expected['structure']==selected['structure']
            counts[2] += 1
        controls={name:BIO['score'](gold,[r[i][1] for r in cases],train) for i,name in enumerate(KEYS)}
        oracle=sum(g['structure'] in [p['structure'] for _,p in row] for g,row in zip(gold,cases,strict=True))
        BIO['save'](args.out,group+'-predictions',outputs)
        BIO['save'](args.out,group+'-measures',dict(selector=native,controls=controls,oracle=oracle))
        print(json.dumps(dict(group=group,n=native['total'],selector=native['exact'],oracle=oracle,
                              selected_intent=native['intent'],minimum_family=native['min_family'],
                              controls={k:v['exact'] for k,v in controls.items()})),flush=True)
    counts = np.array(list(by_author.values()))
    rng = np.random.default_rng(961596)
    samples = counts[rng.integers(len(counts),size=(8000,len(counts)))].sum(axis=1)
    gains = (samples[:,1]-samples[:,0])/samples[:,2]
    interval = np.percentile(gains,[2.5,97.5]).tolist()
    BIO['save'](args.out,'paired-localizer-bootstrap',
                dict(localizers=len(counts),iterations=len(gains),gain_95=interval,
                     observed_gain=float((counts[:,1]-counts[:,0]).sum()/counts[:,2].sum())))


if __name__=='__main__':
    main()
