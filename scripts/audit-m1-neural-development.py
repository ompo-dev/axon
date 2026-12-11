"""From-scratch byte recurrent language development; independent research audit.

No pretrained weights, response templates, or external inference API.
Run at root: python -u scripts/audit-m1-neural-development.py
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import hashlib
import gzip
import json
import math
import re
import sys
import struct
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path('.axon-memory/m1-recovery-20261128')
OUT = Path(os.environ.get('AXON_NEURAL_RUN', '.axon-memory/m1-neural-development-20261211'))
WIDTHS = (1, 2, 3, 4, 5, 8, 16, 32, 64, 128)
B, T, STEPS = 24, 32, 80
SEED = 20261211
OASST_REV = 'fdf72ae0827c1cda404aff25b6603abec9e3399b'
OASST_SHA = '286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c'


def emit(**kw):
    print(json.dumps(kw, ensure_ascii=True), flush=True)


def corpus():
    read = lambda p: json.loads((ROOT / p).read_text(encoding='utf-8'))
    train = read('train.json')
    workers = read('train-workers.json')
    held = {r['text'].strip() for r, w in zip(train, workers) if str(w) == '12'}
    dev = {r['text'].strip() for r in read('dev-input.json')}
    rows = {r['text'].strip() for r, w in zip(train, workers) if str(w) != '12'}
    for r in read('plue-train-sample/train.json'):
        rows.update(r[k].strip() for k in ('premise', 'hypothesis'))
    rows -= held | dev
    splits = [[], [], []]
    for s in sorted(rows):
        if not s or '\n' in s:
            continue
        h = int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], 'little') % 100
        splits[0 if h < 90 else 1 if h < 95 else 2].append(s)
    def pack(rows):
        return np.frombuffer(('\n'.join(rows) + '\n').encode(), dtype=np.uint8)
    data = [pack(s) for s in splits] + [pack(sorted(held)), pack(sorted(dev))]
    emit(event='corpus', unique_lines=[len(s) for s in splits], bytes=[len(x) for x in data],
         train_sha=hashlib.sha256(data[0]).hexdigest(), held_unique=len(held), dev_unique=len(dev))
    return data


def batches(data, seed, count):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        ix = rng.integers(0, len(data) - T - 1, size=B)[:, None] + np.arange(T+1)
        z = data[ix].T
        yield z[:-1], z[1:]


def softmax(a):
    z = np.exp(a - a.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


class Cell:
    def __init__(self, n, seed, leak=1., vocab=256):
        rng = np.random.default_rng(seed)
        rand = lambda *s: rng.normal(0, .12, s).astype(np.float32)
        self.p = dict(e=rand(vocab, n), r=rand(n, n) / math.sqrt(n),
                      o=rand(n, vocab), b=np.zeros(vocab, np.float32))
        self.leak = np.full(n, leak, np.float32)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step = 0

    def grow(self, n, seed, leak):
        old = len(self.leak)
        assert n >= old
        c = Cell(n, seed, leak, len(self.p['b']))
        c.p['e'][:, :old] = self.p['e']
        c.p['r'][:old, :old] = self.p['r']
        c.p['r'][old:, :old] = 0
        c.p['o'][:old] = self.p['o']
        c.p['o'][old:] = 0
        c.p['b'][:] = self.p['b']
        c.leak[:old] = self.leak
        if 'c' in self.p:
            c.add_context()
            c.p['c'][:, :old] = self.p['c']
        # Inherit Adam moments for existing coordinates, reset newborn ones.
        for dest, src in ((c.m, self.m), (c.v, self.v)):
            for k, sl in (('e', (slice(None), slice(old))), ('r', (slice(old), slice(old))),
                          ('o', (slice(old), slice(None))), ('b', slice(None))):
                dest[k][sl] = src[k]
            if 'c' in self.p:
                dest['c'][:, :old] = src['c']
        c.step = self.step
        return c

    def forward(self, x, cue=None):
        p = self.p
        h = np.zeros((len(x)+1, x.shape[1], len(self.leak)), np.float32)
        a = np.empty_like(h[1:])
        context = 0 if cue is None else cue @ p['c']
        for t in range(len(x)):
            a[t] = np.tanh(p['e'][x[t]] + h[t] @ p['r'] + context)
            h[t+1] = h[t] + self.leak * (a[t] - h[t])
        return h, a, h[1:] @ p['o'] + p['b']

    def train(self, x, y, cue=None, mask=None):
        h, a, z = self.forward(x, cue)
        p = self.p
        dy = softmax(z).reshape(-1, len(p['b']))
        dy[np.arange(y.size), y.ravel()] -= 1
        if mask is not None:
            dy *= mask.reshape(-1,1)
        dy /= y.size if mask is None else int(mask.sum())
        g = dict(o=h[1:].reshape(-1, len(self.leak)).T @ dy,
                 b=dy.sum(axis=0), r=np.zeros_like(p['r']), e=np.zeros_like(p['e']))
        dh = (dy @ p['o'].T).reshape(h[1:].shape)
        back = np.zeros_like(h[0])
        if 'c' in p:
            g['c'] = np.zeros_like(p['c'])
        dc = np.zeros_like(back)
        for t in reversed(range(len(x))):
            back += dh[t]
            da = back * self.leak * (1-a[t]*a[t])
            np.add.at(g['e'], x[t], da)
            g['r'] += h[t].T @ da
            if cue is not None:
                dc += da
            back = back * (1-self.leak) + da @ p['r'].T
        if cue is not None:
            g['c'] = cue.T @ dc
        norm = math.sqrt(sum(float(np.sum(v*v)) for v in g.values()))
        self.step += 1
        for k, v in g.items():
            v *= min(1., 1. / max(norm, 1e-9))
            self.m[k] = .9*self.m[k] + .1*v
            self.v[k] = .999*self.v[k] + .001*v*v
            p[k] -= .003 * (self.m[k]/(1-.9**self.step)) / (np.sqrt(self.v[k]/(1-.999**self.step))+1e-8)

    def evaluate(self, samples):
        loss = hits = count = 0
        for x, y in samples:
            z = self.forward(x)[2].reshape(-1, len(self.p['b']))
            probs = softmax(z)
            loss -= float(np.log(np.maximum(probs[np.arange(y.size), y.ravel()], 1e-30)).sum())
            hits += int(np.sum(z.argmax(axis=1) == y.ravel()))
            count += y.size
        return dict(bpb=loss/count/math.log(2), accuracy=hits/count, targets=count)

    def generate(self, prefix, n, seed, cue=None):
        h = np.zeros(len(self.leak), np.float32)
        p = self.p
        rng = np.random.default_rng(seed)
        out = bytearray(prefix.encode())
        context = 0 if cue is None else cue @ p['c']
        for b in out:
            h += self.leak * (np.tanh(p['e'][b] + h @ p['r'] + context)-h)
        for _ in range(n):
            prob = softmax((h @ p['o'] + p['b'])/.7).astype(np.float64)
            b = int(rng.choice(256, p=prob/prob.sum()))
            out.append(b)
            h += self.leak * (np.tanh(p['e'][b] + h @ p['r'] + context)-h)
        return out.decode('utf-8', errors='replace')

    def save(self, path):
        with path.open('xb') as f:
            np.savez_compressed(f, **self.p, leak=self.leak, step=self.step,
                                **{'m_'+k:v for k,v in self.m.items()},
                                **{'v_'+k:v for k,v in self.v.items()})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            c = cls(len(d['leak']), SEED, vocab=len(d['b']))
            if 'c' in d:
                c.add_context()
            for k in c.p:
                c.p[k][:] = d[k]
                if 'm_'+k in d:
                    c.m[k][:], c.v[k][:] = d['m_'+k], d['v_'+k]
            c.leak[:] = d['leak']
            c.step = int(d['step']) if 'step' in d else 0
        return c

    def add_context(self):
        self.p['c'] = np.zeros((256, len(self.leak)), np.float32)
        self.m['c'] = np.zeros_like(self.p['c'])
        self.v['c'] = np.zeros_like(self.p['c'])

    def size(self):
        return sum(a.nbytes for a in self.p.values()) + self.leak.nbytes


def bigram(data, samples):
    c = np.ones((256, 256), np.float64) * .1
    np.add.at(c, (data[:-1], data[1:]), 1)
    c /= c.sum(axis=1, keepdims=True)
    loss = hits = n = 0
    for x, y in samples:
        p = c[x]
        loss -= np.log2(c[x, y]).sum()
        hits += int(np.sum(p.argmax(axis=-1) == y))
        n += y.size
    return dict(bpb=float(loss/n), accuracy=hits/n, targets=n, bytes=c.nbytes)


def main():
    OUT.mkdir(exist_ok=False)
    fit, val, test, author, dev = corpus()
    selection = list(batches(val, SEED+1, 20))
    evaluation = [list(batches(d, SEED+2, 40)) for d in (test, author, dev)]
    emit(event='bigram', results=[bigram(fit, s) for s in evaluation])
    parent = Cell(1, SEED)
    fixed = Cell(WIDTHS[-1], SEED)
    prev = None
    for gen, width in enumerate(WIDTHS):
        start = time.perf_counter()
        sample = list(batches(fit, SEED+100+gen, STEPS))
        candidates = [(1., parent)] if gen == 0 else [(leak, parent.grow(width, SEED+gen, leak)) for leak in (1., .25)]
        if gen:
            old = parent.forward(selection[0][0])[2]
            for _, child in candidates:
                assert np.max(np.abs(old-child.forward(selection[0][0])[2])) < 2e-5
        receipts = []
        for leak, child in candidates:
            for x, y in sample:
                child.train(x, y)
            r = child.evaluate(selection)
            receipts.append((r['bpb'], child))
            emit(event='candidate', generation=gen, neurons=width, newborn_leak=leak, **r)
        parent = min(receipts, key=lambda x:x[0])[1]
        # Fixed-width control sees identical steps and examples as a lineage.
        for x, y in sample:
            fixed.train(x, y)
        r = parent.evaluate(selection)
        f = fixed.evaluate(selection)
        emit(event='generation', generation=gen, neurons=width, bytes=parent.size(),
             bpb=r['bpb'], accuracy=r['accuracy'], fixed_bpb=f['bpb'],
             delta=None if prev is None else prev-r['bpb'],
             cumulative_targets=(gen+1)*STEPS*B*T,
             population_targets=(1+2*gen)*STEPS*B*T,
             seconds=time.perf_counter()-start)
        prev = r['bpb']
    for name, model in [('evolved', parent), ('fixed', fixed)]:
        model.save(OUT / (name+'.npz'))
        emit(event='final', name=name, neurons=len(model.leak), bytes=model.size(),
             results=[model.evaluate(s) for s in evaluation])
        for i, p in enumerate(('Uma pessoa', 'O mundo', 'Eu quero', 'Como funciona')):
            emit(event='sample', name=name, prefix=p, text=model.generate(p, 100, SEED+i))


def dialogues():
    path = OUT / 'oasst-ready.jsonl.gz'
    assert path.stat().st_size == 34196309
    assert hashlib.sha256(path.read_bytes()).hexdigest() == OASST_SHA
    messages = {}
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            m = json.loads(line)
            if m.get('lang') in ('pt', 'pt-BR') and m.get('review_result') is True and not m.get('deleted') and not m.get('synthetic'):
                messages[m['message_id']] = m
    splits = [[], [], []]
    seen = set()
    for m in sorted(messages.values(), key=lambda m:m['message_id']):
        p = messages.get(m.get('parent_id'))
        if m['role'] != 'assistant' or not p or p['role'] != 'prompter' or m.get('rank') not in (0, None):
            continue
        prompt, answer = p['text'].strip(), m['text'].strip()
        if not prompt or not answer or (prompt, answer) in seen:
            continue
        seen.add((prompt, answer))
        h = int.from_bytes(hashlib.sha256(m['message_tree_id'].encode()).digest()[:4], 'little') % 100
        splits[0 if h < 80 else 1 if h < 90 else 2].append((prompt, answer))
    emit(event='dialogue_corpus', pairs=[len(x) for x in splits],
         source_sha=OASST_SHA, revision=OASST_REV)
    assert all(splits)
    return splits


def fetch_dialogue():
    from urllib.request import urlopen
    url = ('https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/'+OASST_REV+
           '/2023-04-12_oasst_ready.messages.jsonl.gz')
    with urlopen(url, timeout=30) as response:
        data = response.read(34196310)
    assert len(data)==34196309 and hashlib.sha256(data).hexdigest()==OASST_SHA
    with (OUT/'oasst-ready.jsonl.gz').open('xb') as f:
        f.write(data)


def dialog_data(rows):
    return np.frombuffer(('\n'.join('Pessoa: '+p+'\nAXON: '+a+'\n' for p,a in rows)).encode(), np.uint8)


def conditional(model, rows):
    # Same reference answer; true versus another prompt, matched suffix length.
    true = wrong = count = 0
    for i, (p, a) in enumerate(rows):
        good = ('Pessoa: '+p+'\nAXON: ').encode()[-96:]
        bad = ('Pessoa: '+rows[(i+1)%len(rows)][0]+'\nAXON: ').encode()[-96:]
        n = min(len(good), len(bad))
        answer = a.encode()[:64]
        z = np.stack([np.frombuffer(v[-n:]+answer, np.uint8) for v in (good, bad)], axis=1)
        probs = softmax(model.forward(z[:-1])[2][n-1:])
        loss = -np.log2(np.maximum(probs[np.arange(len(answer))[:,None], np.arange(2), z[n:]], 1e-30)).sum(axis=0)
        true += float(loss[0]); wrong += float(loss[1]); count += len(answer)
    return dict(answer_bpb=true/count, shuffled_prompt_bpb=wrong/count, targets=count)


def evolve_dialogue():
    global B, T
    B, T = 16, 64
    fit, val, *_ = corpus()
    train, held, test = dialogues()
    dialogue = dialog_data(train)
    eval_dialog = list(batches(dialog_data(held), SEED+30, 24))
    eval_text = list(batches(val, SEED+31, 24))
    parent = Cell.load(OUT / 'evolved.npz')
    emit(event='dialogue_before', text=parent.evaluate(eval_text), dialogue=parent.evaluate(eval_dialog),
         conditional=conditional(parent, held), optimizer_reset=parent.step == 0)
    for gen in range(3):
        start = time.perf_counter()
        n = len(parent.leak)
        candidates = [(n, parent.grow(n, SEED+gen, 1.)),
                      (min(n*2, 512), parent.grow(min(n*2, 512), SEED+gen, .5))]
        if candidates[0][0] == candidates[1][0]:
            candidates.pop()
        for width, child in candidates:
            assert np.max(np.abs(parent.forward(eval_text[0][0])[2]-child.forward(eval_text[0][0])[2])) < 3e-5
        sample = list(batches(dialogue, SEED+200+gen, 240))
        replay = iter(batches(fit, SEED+300+gen, 80))
        sample = [v for i,p in enumerate(sample) for v in ([next(replay),p] if i%3==0 else [p])]
        scored = []
        for width, child in candidates:
            for x,y in sample:
                child.train(x,y)
            d, t = child.evaluate(eval_dialog), child.evaluate(eval_text)
            score = .75*d['bpb'] + .25*t['bpb']
            scored.append((score, width, child))
            emit(event='dialogue_candidate', generation=gen, neurons=width, bytes=child.size(),
                 score=score, dialogue=d, text=t, conditional=conditional(child, held))
        # Growth must beat same-width continuation by 0.02 bits/byte.
        winner = scored[0]
        if len(scored)>1 and scored[1][0] < winner[0]-.02:
            winner = scored[1]
        parent = winner[2]
        emit(event='dialogue_generation', generation=gen, neurons=winner[1], score=winner[0],
             targets_per_candidate=len(sample)*B*T, seconds=time.perf_counter()-start)
        parent.save(OUT / ('dialogue-gen'+str(gen)+'.npz'))
    emit(event='dialogue_final', neurons=len(parent.leak), bytes=parent.size(),
         test=parent.evaluate(list(batches(dialog_data(test), SEED+32, 40))),
         conditional=conditional(parent, test))
    for i,p in enumerate(('O que é água?', 'Como posso aprender matemática?', 'Qual é a capital do Brasil?')):
        emit(event='dialogue_sample', prompt=p, text=parent.generate('Pessoa: '+p+'\nAXON: ', 150, SEED+i))


def prompt_cue(p):
    b = np.frombuffer(p.lower().encode()[:2048], np.uint8).astype(np.int32)
    v = np.zeros(256, np.float32)
    np.add.at(v, b, 1.)
    np.add.at(v, (b[:-1]*31+b[1:]*131+97)%256, 1.)
    v /= max(float(np.linalg.norm(v)), 1e-8)
    return v


def cue_eval(model, rows):
    loss = np.zeros(3, np.float64)
    count = 0
    for i,(p,a) in enumerate(rows):
        prefix = b'AXON: '
        answer = a.encode()[:64]
        x = np.frombuffer(prefix+answer, np.uint8)
        x = np.repeat(x[:,None], 3, axis=1)
        cues = np.stack([prompt_cue(p), prompt_cue(rows[(i+1)%len(rows)][0]), np.zeros(256,np.float32)])
        prob = softmax(model.forward(x[:-1], cues)[2][len(prefix)-1:])
        loss -= np.log2(np.maximum(prob[np.arange(len(answer))[:,None],np.arange(3),x[len(prefix):]],1e-30)).sum(axis=0)
        count += len(answer)
    return dict(correct_bpb=loss[0]/count, shuffled_bpb=loss[1]/count, zero_bpb=loss[2]/count, targets=count)


def persistent_context():
    global B, T
    B,T = 16,64
    fit, val, *_ = corpus()
    train, held, test = dialogues()
    rows = [(prompt_cue(p), np.frombuffer(b'AXON: '+a.encode(),np.uint8)) for p,a in train]
    rows = [(c,a) for c,a in rows if len(a)>T]
    rng = np.random.default_rng(SEED+500)
    replay = iter(batches(fit,SEED+501,160))
    samples = []
    for step in range(640):
        if step%4==0:
            x,y = next(replay)
            samples.append((x,y,np.zeros((B,256),np.float32)))
        else:
            chosen = [rows[i] for i in rng.integers(len(rows),size=B)]
            z = np.stack([a[start:start+T+1] for _,a in chosen for start in [0 if rng.random()<.5 else int(rng.integers(len(a)-T))]],axis=1)
            samples.append((z[:-1],z[1:],np.stack([c for c,_ in chosen])))
    text_eval = list(batches(val,SEED+502,24))
    for name in ('correct','shuffled'):
        model = Cell.load(OUT/'dialogue-gen2.npz')
        model.add_context()
        emit(event='cue_before', name=name, held=cue_eval(model,held), text=model.evaluate(text_eval))
        for i,(x,y,c) in enumerate(samples):
            model.train(x,y,c if name=='correct' else np.roll(c,1,axis=0))
            if (i+1)%160==0:
                emit(event='cue_epoch',name=name,steps=i+1,held=cue_eval(model,held),text=model.evaluate(text_eval))
        model.save(OUT/('cue-'+name+'.npz'))
        emit(event='cue_final',name=name,bytes=model.size(),test=cue_eval(model,test))
        for i,p in enumerate(('O que é água?', 'Como posso aprender matemática?', 'Qual é a capital do Brasil?')):
            emit(event='cue_sample',name=name,prompt=p,text=model.generate('AXON: ',120,SEED+i,prompt_cue(p)))


def export_native():
    model = Cell.load(OUT/'cue-correct.npz')
    n = len(model.leak)
    data = b'AXNL0001'+struct.pack('<I',n)+b''.join(np.asarray(v,dtype='<f4').tobytes() for v in
         [model.p[k] for k in ('e','r','o','b','c')]+[model.leak])
    checksum = 14695981039346656037
    for b in data:
        checksum = ((checksum^b)*1099511628211)&((1<<64)-1)
    with (OUT/'neural.axnl').open('xb') as f:
        f.write(data+struct.pack('<Q',checksum))
    prompts = ['O que é água?', 'Como posso aprender matemática?', 'Qual é a capital do Brasil?']
    fixture = bytearray()
    for prompt in prompts:
        p = prompt.encode()
        z = np.frombuffer(b'AXON: ',np.uint8)[:,None]
        logits = model.forward(z,prompt_cue(prompt)[None,:])[2][-1,0]
        fixture.extend(struct.pack('<I',len(p))+p+np.asarray(logits,dtype='<f4').tobytes())
    with (OUT/'native-parity.bin').open('xb') as f:
        f.write(fixture)
    emit(event='native_export',neurons=n,bytes=len(data)+8,parity_logits=len(prompts)*256)


def self_check():
    # Verify inheritance of a trained persistent context, including Adam
    # moments; compare whole trajectories, not just the final output.
    parent = Cell.load(OUT/'cue-correct.npz')
    rng = np.random.default_rng(SEED)
    x = rng.integers(0,256,size=(64,8),dtype=np.uint8)
    cue = rng.normal(0,.1,size=(8,256)).astype(np.float32)
    old = parent.forward(x,cue)[2]
    child = parent.grow(256,SEED+42,.5)
    delta = float(np.max(np.abs(old-child.forward(x,cue)[2])))
    assert delta < 1e-3
    assert child.step==parent.step
    assert np.array_equal(child.m['c'][:,:128],parent.m['c'])
    assert np.array_equal(child.v['c'][:,:128],parent.v['c'])
    assert np.all(child.m['c'][:,128:]==0)
    before = child.p['c'].copy()
    child.train(x,np.roll(x,-1,axis=0),cue)
    assert np.all(np.isfinite(child.p['c'])) and not np.array_equal(before,child.p['c'])
    emit(event='growth_context_contract',parent=128,child=256,logits=old.size,max_error=delta,
         inherited_optimizer=True,training_after_birth=True)


def lexical_development():
    """Reversible learned byte chunks; matched raw-byte training windows."""
    fit, val, test, *_ = corpus()
    train, held, dialogue_test = dialogues()
    pattern = re.compile(rb'\s*[^\s]+|\s+')
    counts = Counter(pattern.findall(fit.tobytes()))
    for _, a in train:
        counts.update(pattern.findall(a.encode()))
    pieces = [bytes([i]) for i in range(256)]
    pieces += [b for b,n in sorted(counts.items(),key=lambda x:(-x[1],x[0])) if 2<=len(b)<=24][:768]
    ids = {b:i for i,b in enumerate(pieces)}
    def encode(raw):
        return [i for p in pattern.findall(raw) for i in ([ids[p]] if p in ids else list(p))]
    assert b''.join(pieces[i] for i in encode(fit.tobytes()))==fit.tobytes()
    def raw_batches(text, pairs, seed, steps):
        rng = np.random.default_rng(seed)
        rows = [(prompt_cue(p),b'AXON: '+a.encode()) for p,a in pairs]
        rows = [(c,b) for c,b in rows if len(b)>=97]
        for step in range(steps):
            data,cues=[],[]
            for _ in range(16):
                if rows and step%2:
                    c,b = rows[int(rng.integers(len(rows)))]
                else:
                    c,b = np.zeros(256,np.float32),text
                start = int(rng.integers(len(b)-96))
                data.append(bytes(b[start:start+97])); cues.append(c)
            yield data,np.stack(cues)
    def pack(data, lexical):
        seq = [[r[0]]+encode(r[1:]) if lexical else list(r) for r in data]
        z = np.zeros((max(map(len,seq)),len(seq)),np.int32)
        mask = np.zeros((len(z)-1,len(seq)),np.float32)
        for j,s in enumerate(seq):
            z[:len(s),j] = s
            mask[:len(s)-1,j] = 1
        return z[:-1],z[1:],mask
    parent = Cell.load(OUT/'cue-correct.npz')
    n=len(parent.leak)
    def expanded():
        c=Cell(n,SEED+700,vocab=len(pieces)); c.add_context()
        for k in ('r','c'):
            c.p[k][:]=parent.p[k]
        c.leak[:]=parent.leak
        c.p['e'][:256]=parent.p['e']; c.p['o'][:,:256]=parent.p['o']; c.p['b'][:256]=parent.p['b']
        for i,p in enumerate(pieces[256:],256):
            ix=list(p)
            c.p['e'][i]=parent.p['e'][ix].mean(axis=0)
            c.p['o'][:,i]=parent.p['o'][:,ix].mean(axis=1)
            c.p['b'][i]=-6.
        # Both branches restart optimizer moments for this matched experiment.
        return c
    byte=Cell.load(OUT/'cue-correct.npz')
    byte.step=0
    for k in byte.p: byte.m[k].fill(0);byte.v[k].fill(0)
    samples=list(raw_batches(fit,train,SEED+701,480))
    selection=list(raw_batches(val,held,SEED+702,24))
    evaluation=list(raw_batches(test,dialogue_test,SEED+703,32))
    def score(model,rows,lexical):
        loss=0.;tokens=0
        for data,c in rows:
            x,y,m=pack(data,lexical)
            prob=softmax(model.forward(x,c)[2])
            p=np.take_along_axis(prob,y[...,None],axis=-1)[...,0]
            loss-=float((np.log2(np.maximum(p,1e-30))*m).sum());tokens+=int(m.sum())
        return dict(canonical_bpb=loss/(len(rows)*16*96),tokens=tokens,raw_bytes=len(rows)*16*96)
    def generate(model,prompt,seed):
        rng=np.random.default_rng(seed); h=np.zeros(n,np.float32);p=model.p
        c=prompt_cue(prompt)@p['c']; out=bytearray()
        for b in encode(b'AXON: '): h+=model.leak*(np.tanh(p['e'][b]+h@p['r']+c)-h)
        while len(out)<160:
            prob=softmax((h@p['o']+p['b'])/.7).astype(np.float64)
            b=int(rng.choice(len(pieces),p=prob/prob.sum()));out.extend(pieces[b])
            h+=model.leak*(np.tanh(p['e'][b]+h@p['r']+c)-h)
        return out.decode('utf-8',errors='replace')
    for name,model,lexical in [('bytes',byte,False),('learned_chunks',expanded(),True)]:
        start=time.perf_counter();emit(event='lexical_before',name=name,selection=score(model,selection,lexical))
        for i,(data,c) in enumerate(samples):
            x,y,m=pack(data,lexical);model.train(x,y,c,m)
            if (i+1)%160==0:emit(event='lexical_epoch',name=name,steps=i+1,selection=score(model,selection,lexical))
        model.save(OUT/('lexical-'+name+'.npz'))
        emit(event='lexical_final',name=name,vocabulary=len(model.p['b']),bytes=model.size(),
             seconds=time.perf_counter()-start,evaluation=score(model,evaluation,lexical),
             exposed_raw_bytes=len(samples)*16*96)
        if lexical:
            for i,p in enumerate(('O que é água?', 'Como posso aprender matemática?', 'Qual é a capital do Brasil?')):
                emit(event='lexical_sample',prompt=p,text=generate(model,p,SEED+i))
        else:
            for i,p in enumerate(('O que é água?', 'Como posso aprender matemática?', 'Qual é a capital do Brasil?')):
                emit(event='lexical_sample',name=name,prompt=p,text=model.generate('AXON: ',160,SEED+i,prompt_cue(p)))
    with (OUT/'learned-chunks.json').open('x',encoding='utf-8') as f:
        json.dump([p.hex() for p in pieces],f)


if __name__ == '__main__':
    if sys.argv[1:] == ['--dialogue']:
        evolve_dialogue()
    elif sys.argv[1:] == ['--context']:
        persistent_context()
    elif sys.argv[1:] == ['--export-rust']:
        export_native()
    elif sys.argv[1:] == ['--self-check']:
        self_check()
    elif sys.argv[1:] == ['--fetch-dialogue']:
        fetch_dialogue()
    elif sys.argv[1:] == ['--lexical']:
        lexical_development()
    else:
        main()
