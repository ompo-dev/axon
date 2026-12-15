"""Shared contextual features for joint intent and BIO labeling.

Train on one MASSIVE locale, choose epochs on its non-reserved dev split, and
evaluate the independent localization workers and original test only on request.
The label-free forward path uses a compact tensor model and explicit BIO decoding.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import runpy
import time
import zlib

import numpy as np
import torch
from torch import nn

BIO = runpy.run_path(str(Path(__file__).with_name('audit-m1-massive-bio.py')))
canonical, annotation, spans = BIO['canonical'], BIO['annotation'], BIO['extract']
save, score, viterbi = BIO['save'], BIO['score'], BIO['viterbi']
SEED = 417237
BUCKETS = 4096
WIDTH = 96
LIMIT = 64
PRIOR_SHA = '412a9b5512a44447ee770af2d09cd44cb06ece319370ee65b0e3c373687b3ea0'


class Model(nn.Module):
    def __init__(self, words, intents, tags, prior_width=0):
        super().__init__()
        self.words = nn.Embedding(words, WIDTH, padding_idx=0)
        self.fragments = nn.Embedding(BUCKETS+1, WIDTH, padding_idx=0)
        self.positions = nn.Embedding(LIMIT, WIDTH)
        self.prior = nn.Linear(prior_width, WIDTH, bias=False) if prior_width else None
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(WIDTH, 4, 192, dropout=.13,
                                       batch_first=True, norm_first=True),
            2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(WIDTH)
        self.intent = nn.Linear(WIDTH*2, intents)
        self.join = nn.Linear(WIDTH*2, WIDTH)
        self.slot = nn.Linear(WIDTH*2, tags)

    def forward(self, word, frag, prior=None):
        mask = word == 0
        part = self.fragments(frag).sum(2) / (frag != 0).sum(2, keepdim=True).clamp_min(1).sqrt()
        position = self.positions(torch.arange(word.shape[1], device=word.device))
        x = self.words(word) + part + position
        if self.prior is not None:
            x = x + self.prior(prior)
        x = self.norm(self.blocks(x, src_key_padding_mask=mask))
        aggregate = torch.cat((x.masked_fill(mask.unsqueeze(2), 0).sum(1) /
                               (~mask).sum(1, keepdim=True),
                               x.masked_fill(mask.unsqueeze(2), -torch.inf).amax(1)), dim=1)
        shared = self.join(aggregate).tanh().unsqueeze(1).expand_as(x)
        return self.intent(aggregate), self.slot(torch.cat((x, shared), dim=2))


def encode(word):
    text = '<' + word + '>'
    parts = [text[i:i+n] for n in (2, 3, 4) for i in range(len(text)-n+1)]
    # Retain both boundaries even for an unusually long identifier.
    if len(parts) > 32:
        parts = parts[:16] + parts[-16:]
    return [zlib.crc32(p.encode()) % BUCKETS+1 for p in parts]


def batch(examples, indices, vocab, fragments, prior):
    greatest = max(len(examples[i][0]) for i in indices)
    x = torch.zeros((len(indices), greatest), dtype=torch.long)
    f = torch.zeros((len(indices), greatest, 32), dtype=torch.long)
    p = torch.zeros((len(indices), greatest, 64)) if prior else None
    for j,i in enumerate(indices):
        for k,w in enumerate(examples[i][0]):
            x[j,k] = vocab.get(w, 1)
            fs = fragments[w]
            f[j,k,:len(fs)] = fs
            if p is not None and w in prior:
                p[j,k] = prior[w]
    return x, f, p


def lexical_prior(path, fitting_words, output):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PRIOR_SHA:
        raise ValueError('unexpected fastText range')
    words, values = [], []
    # The last record in the byte range may be incomplete.
    with io.BytesIO(raw[:raw.rindex(b'\n')+1]) as stream:
        if stream.readline().strip().split()[1] != b'300':
            raise ValueError('vector width')
        for line in stream:
            token, vector = line.split(b' ', 1)
            words.append(token.decode('utf8'))
            values.append(np.fromstring(vector.decode('ascii'), dtype=np.float32, sep=' '))
    x = np.stack(values)
    fit = x[[i for i,w in enumerate(words) if w in fitting_words]]
    center = fit.mean(0)
    _, s, projection = np.linalg.svd(fit-center, full_matrices=False)
    scale = s[:64] / len(fit)**.5
    basis = projection[:64].T / scale
    with (output/'prior-projection.npz').open('xb') as artifact:
        np.savez_compressed(artifact, center=center, basis=basis)
    reduced = torch.from_numpy(np.clip((x-center) @ basis, -5, 5).astype(np.float32))
    return dict(zip(words, reduced, strict=True))


def grammar(train, intents, tags):
    classes = list(tags)
    dictionaries = []
    for intent in intents:
        labels = [seq for _, label, seq in train if label == intent]
        domain = set(k for seq in labels for k in seq)
        domain.add('O')
        counts = Counter(pair for seq in labels for pair in zip(seq,seq[1:]))
        valid = np.array([0 if t in domain else -np.inf for t in classes])
        initial = np.array([0 if not t.startswith('I:') else -np.inf for t in classes]) + valid
        transitions = np.array([
            [np.log1p(counts[p,t]) if not t.startswith('I:') or p in (t, 'B:'+t[2:])
             else -np.inf for t in classes] for p in classes])
        transitions -= np.log(np.exp(transitions).sum(1, keepdims=True))
        dictionaries.append((initial, valid + .12*transitions))
    return dictionaries


def raw_vectors(dataset, vocab, prior):
    data = []
    for row in dataset:
        words = canonical(row['utt']).split()
        data.append((words if 0 < len(words) <= LIMIT else ['<invalid>'], row['id'], words))
    fragments = {w:torch.tensor(encode(w), dtype=torch.long) for words, _, _ in data for w in set(words)}
    return [(ix, batch(data,ix,vocab,fragments,prior))
            for offset in range(0,len(data),96)
            if (ix:=list(range(offset,min(offset+96,len(data)))))], data


@torch.inference_mode()
def predict(model, packs, intents, tags, rules):
    model.eval()
    batches, examples = packs
    out = []
    for indices,(x,f,p) in batches:
        intent_logits, slot_logits = model(x,f,p)
        intentscores = intent_logits.log_softmax(-1).numpy()
        emissions = slot_logits.log_softmax(-1).numpy()
        for j,i in enumerate(indices):
            _, cid, words = examples[i]
            if not 0 < len(words) <= LIMIT:
                out.append(dict(id=cid,intent=None,structure=None))
                continue
            candidates = []
            for index in np.argsort(intentscores[j],kind='stable')[-3:][::-1]:
                initial, transitions = rules[index]
                value, path = viterbi(emissions[j,:len(words)],transitions,initial)
                candidates.append((intentscores[j,index]+.25*value/len(words),index,path))
            _,index,path = max(candidates,key=lambda r:r[0])
            label = intents[index]
            out.append(dict(id=cid,intent=label,structure=[label,spans(words,[tags[ix] for ix in path])]))
    return out


def expected(rows):
    annotated = []
    for row in rows:
        try:
            intent, tags = annotation(row)
            slots = spans(canonical(row['utt']).split(), tags)
        except ValueError:
            intent = row['intent']
            slots = [[m[1], canonical(m[2])] for m in BIO['SLOT'].finditer(row['annot_utt'])]
        annotated.append(dict(id=row['id'],intent=intent,structure=[intent,slots]))
    return annotated


def run(args):
    source = args.source.read_bytes()
    digest = sha256(source).hexdigest()
    if BIO['CONTRACT'].get(args.source.stem)!=digest:
        raise ValueError('unrecognized corpus')
    rows = list(map(json.loads,source.splitlines()))
    workers = {r['worker_id'] for r in rows
               if int(sha256(r['worker_id'].encode()).hexdigest()[:8],16)%5==0}
    train = [r for r in rows if r['partition']=='train' and r['worker_id'] not in workers]
    texts = {canonical(r['utt']) for r in train}
    groups = {'development':[r for r in rows if r['partition']=='dev' and r['worker_id'] not in workers]}
    if args.reserve:
        groups['worker'] = [r for r in rows if r['worker_id'] in workers]
        groups['original-test'] = [r for r in rows if r['worker_id'] not in workers and r['partition']=='test']
    excluded = {k:sum(canonical(r['utt']) in texts for r in g) for k,g in groups.items()}
    groups = {k:[r for r in g if canonical(r['utt']) not in texts] for k,g in groups.items()}
    args.output.mkdir()
    save(args.output,'freeze',dict(corpus=digest, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                                 helper=sha256(Path(BIO['__file__']).read_bytes()).hexdigest(),
                                 train=[r['id'] for r in train], workers=sorted(workers),
                                 eval={k:[r['id'] for r in v] for k,v in groups.items()},
                                 overlap=excluded, seed=SEED, epochs=args.epochs,
                                 lexical_prior=PRIOR_SHA if args.prior else None,
                                 torch=torch.__version__, inference='contextual+BIO'))
    start = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    train = [(canonical(r['utt']).split(),*annotation(r)) for r in train
             if 0<len(canonical(r['utt']).split())<=LIMIT]
    intents = sorted(set(r[1] for r in train))
    tags = sorted({t for _,_,ts in train for t in ts})
    tagidx = {k:i for i,k in enumerate(tags)}
    intentidx = {k:i for i,k in enumerate(intents)}
    rules = grammar(train,intents,tags)
    counts = Counter(w for ws,_,_ in train for w in ws)
    vocab = {w:i+2 for i,w in enumerate(sorted(w for w,n in counts.items() if n>=2))}
    cached = {w:torch.tensor(encode(w),dtype=torch.long) for w in counts}
    prior = lexical_prior(args.prior,counts,args.output) if args.prior else {}
    words, fragments, lexical = batch(train, list(range(len(train))), vocab, cached,prior)
    intents_train = torch.tensor([intentidx[r[1]] for r in train])
    tags_train = torch.full(words.shape,-100,dtype=torch.long)
    for i,(_,_,ts) in enumerate(train):
        tags_train[i,:len(ts)] = torch.tensor([tagidx[t] for t in ts])
    training = dict(values={tuple(pair) for ws,_,ts in train for pair in spans(ws,ts)},
                    roles={(it,tuple(role for role,_ in spans(ws,ts))) for ws,it,ts in train})
    model = Model(len(vocab)+2,len(intents),len(tags),64 if prior else 0)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.0004)
    loss = nn.CrossEntropyLoss(ignore_index=-100)
    dev = raw_vectors(groups['development'],vocab,prior)
    ref = expected(groups['development'])
    rng = random.Random(SEED)
    best = (-1,-1)
    metrics = []
    for epoch in range(1,args.epochs+1):
        order = list(range(len(train)))
        rng.shuffle(order)
        model.train()
        for offset in range(0,len(order),96):
            ids = order[offset:offset+96]
            length = max(len(train[i][0]) for i in ids)
            x,f = words[ids,:length],fragments[ids,:length]
            it,y = intents_train[ids],tags_train[ids,:length]
            masked = (torch.rand(x.shape)<.13) & (x>1)
            lx = None if lexical is None else lexical[ids,:length]
            logits, taglogits = model(x.masked_fill(masked,1),f,lx)
            cost = loss(logits,it) + loss(taglogits.flatten(0,1),y.flatten())
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
        schedule.step()
        result = score(ref,predict(model,dev,intents,tags,rules),training)
        summary=dict(epoch=epoch,exact=result['exact'],intent=result['intent'],n=result['total'],
                     min_family=result['min_family'],elapsed=time.perf_counter()-start)
        metrics.append(summary)
        print(json.dumps(summary),flush=True)
        rank = result['exact'],result['intent']
        if rank>best:
            best=rank
            snapshot={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    # Persist only numeric arrays and JSON. Evaluation never deserializes pickle.
    with (args.output/'weights.npz').open('xb') as out:
        np.savez_compressed(out,**{k:v.numpy() for k,v in snapshot.items()})
    save(args.output,'layout',dict(vocab=vocab,intents=intents,tags=tags,training_metrics=metrics))
    with np.load(args.output/'weights.npz',allow_pickle=False) as data:
        model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    for name,group in groups.items():
        outputs=predict(model,raw_vectors(group,vocab,prior),intents,tags,rules)
        gold=expected(group)
        save(args.output,name+'-predictions',outputs)
        save(args.output,name+'-expected',gold)
        report=score(gold,outputs,training)
        save(args.output,name+'-scores',report)
        print(json.dumps(dict(group=name,**{k:report[k] for k in ('total','exact','intent','coverage','min_family')})),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--epochs',type=int,default=18)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--reserve',action='store_true')
    parser.add_argument('--prior',type=Path)
    args=parser.parse_args()
    if not (1<=args.epochs<=64 and 1<=args.threads<=8):
        parser.error('training budget')
    run(args)
