"""Controlled algebra/association and language probe, not M1 admission.

Run from repo root: python scripts/audit-m1-multisign.py
No new dependencies in AXON runtime. NumPy is used only by this audit.
"""
import hashlib
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np


def ray_add(a, b):
    s, m = a
    t, n = b
    if s == t:
        return (s, m + n)
    return (s, m - n) if m > n else (t, n - m) if n > m else (0, 0)


def algebra():
    for q in (2, 3, 4):
        values = [(0, 0)] + [(s, m) for s in range(q) for m in range(1, 5)]
        bad = sum(ray_add(ray_add(a, b), c) != ray_add(a, ray_add(b, c))
                  for a, b, c in itertools.product(values, repeat=3))
        # Canonical zero: ray_add treats zero like an identity.
        assert all(ray_add(a, (0, 0)) == a for a in values)
        assert all((a + b - b) % q == a for a, b in itertools.product(range(q), repeat=2))
        assert all(((a + b) + c) % q == (a + (b + c)) % q
                   for a, b, c in itertools.product(range(q), repeat=3))
        print(json.dumps(dict(test='algebra', q=q, triples=len(values)**3,
                              nonassociative=bad, phase_group='pass')))


def phase_table(q):
    # Roots of unity; q=2 is represented by one real coordinate.
    if q == 2:
        return np.array([[1.], [-1.]], dtype=np.float32)
    a = np.arange(q) * (2 * np.pi / q)
    return np.stack((np.cos(a), np.sin(a)), axis=1).astype(np.float32)


def memory():
    # Same 2048-byte float32 memory state, 64 candidate objects, paired seeds.
    # Keys/codebook and transient buffers are excluded identically in each case.
    for load in (8, 32, 64, 128):
        for q, collapsed in ((2, False), (3, True), (4, True), (3, False), (4, False)):
            table = phase_table(q)
            d = 512 // table.shape[1]
            scores = [0, 0, 0, 0]
            total = 0
            changes = 0
            elapsed = 0.
            for seed in range(16):
                rng = np.random.default_rng(20261211 + seed)
                keys = rng.integers(q, size=(load, d))
                items = rng.integers(q, size=(64, d))
                labels = rng.integers(64, size=load)
                bound = (keys + items[labels]) % q
                order = rng.permutation(load)
                noise = rng.random((load, d))
                flip = rng.integers(1, q, size=(load, d))
                noisy = (keys + (noise < .15) * flip) % q
                # Uniform nonzero phase change has mean cosine -1/(q-1).
                # Choose p so expected key correlation is 0.70 for every q.
                matched = (keys + (noise < .30 * (q-1) / q) * flip) % q
                def bundle(rows):
                    if not collapsed:
                        return table[rows].sum(axis=0)
                    # Ray subtraction, exact integer magnitudes. Two int32
                    # arrays represent 2048 bytes, like the vector memory.
                    s = np.zeros(d, dtype=np.int32)
                    m = np.zeros(d, dtype=np.int32)
                    for r in rows:
                        same = s == r
                        s = np.where((~same) & (m <= 1), r, s).astype(np.int32)
                        m = np.where(same, m + 1, np.abs(m - 1)).astype(np.int32)
                    return table[s] * m[:, None].astype(np.float32)
                start = time.perf_counter()
                a, b = bundle(bound), bundle(bound[order])
                changes += int(not np.allclose(a, b, atol=1e-5))
                def decode(state, query):
                    # Compute phase binding of each candidate with each key.
                    # Batched query sizes kept small; ties count as failure.
                    good = 0
                    for i, k in enumerate(query):
                        candidates = table[(items + k) % q]
                        sim = np.einsum('ndc,dc->n', candidates, state)
                        best = np.max(sim)
                        good += int(sim[labels[i]] >= best - 1e-5 and np.sum(sim >= best - 1e-5) == 1)
                    return good
                scores[0] += decode(a, keys)
                scores[1] += decode(a, noisy)
                scores[2] += decode(b, keys)
                scores[3] += decode(a, matched)
                total += load
                elapsed += time.perf_counter() - start
            print(json.dumps(dict(test='memory', q=q, collapsed=collapsed, load=load,
                                  bytes=2048, dimensions=d, clean=scores[0], noisy=scores[1],
                                  shuffled=scores[2], matched_noise=scores[3], total=total, reorder_changes=changes,
                                  seeds=16, elapsed_ms=round(elapsed*1000, 2))))


def language(ridge=False):
    # Real previously consumed MASSIVE pt-PT development set. No new reserve.
    # A simple normalized class centroid, not the AXON's learned full reader.
    root = Path('.axon-memory/m1-recovery-20261128')
    read = lambda p: json.loads((root / p).read_text(encoding='utf-8'))
    train, workers = read('train.json'), read('train-workers.json')
    inputs, labels = read('dev-input.json'), read('dev-labels.json')
    assert len(train) == len(workers) == 8526 and len(inputs) == len(labels) == 1504
    assert all(a['id'] == b['id'] for a, b in zip(inputs, labels))
    names = sorted({r['intent'] for r in train})
    idx = {v: i for i, v in enumerate(names)}
    y = np.array([idx[r['intent']] for r in train])
    dy = np.array([idx[r['intent']] for r in labels])
    fit = np.array([str(w) != '12' for w in workers])
    assert (fit.sum(), (~fit).sum()) == (6840, 1686)

    def features(text):
        w = re.findall(r'\w+', text.lower())
        f = ['w:' + x for x in w] + ['b:' + a + ' ' + b for a, b in zip(w, w[1:])]
        for x in w:
            t = '^' + x + '$'
            f.extend('c:' + t[i:i+3] for i in range(len(t)-2))
        return f

    texts = [features(r['text']) for r in train + inputs]
    for seed in (17, 31, 53):
        vocab = {s for row in texts for s in row}
        hashes = {s: int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8,
                                                  person=seed.to_bytes(8, 'little')).digest(), 'little')
                  for s in vocab}
        hashed = [np.array([hashes[s] for s in row], dtype=np.uint64) for row in texts]
        for q in (2, 3, 4):
            table = phase_table(q)
            width = table.shape[1]
            d = 1024 // width
            start = time.perf_counter()
            x = np.zeros((len(texts), d, width), dtype=np.float32)
            for i, h in enumerate(hashed):
                buckets = (h % d).astype(np.intp)
                phases = ((h >> 32) % q).astype(np.intp)
                np.add.at(x[i], buckets, table[phases])
            x = x.reshape(len(texts), 1024)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

            def prototypes(mask):
                if ridge:
                    a = x[:len(y)][mask]
                    targets = np.eye(len(names), dtype=np.float32)[y[mask]]
                    gram = a.T @ a
                    gram.flat[::1025] += 1.0  # fixed ridge penalty, not tuned on dev
                    return np.linalg.solve(gram, a.T @ targets).T.copy()
                p = np.zeros((len(names), 1024), dtype=np.float32)
                np.add.at(p, y[mask], x[:len(y)][mask])
                p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9)
                return p
            p = prototypes(fit)
            held = int(np.sum(np.argmax(x[:len(y)][~fit] @ p.T, axis=1) == y[~fit]))
            p = prototypes(np.ones(len(y), dtype=bool))
            outer = int(np.sum(np.argmax(x[len(y):] @ p.T, axis=1) == dy))
            print(json.dumps(dict(test='language_ridge' if ridge else 'language', q=q, seed=seed, dimensions=d,
                                  bytes=p.nbytes, held=held, held_total=int((~fit).sum()),
                                  development=outer, development_total=len(dy),
                                  elapsed_ms=round((time.perf_counter()-start)*1000, 2))))


if __name__ == '__main__':
    if sys.argv[1:] == ['--ridge']:
        language(ridge=True)
    else:
        algebra()
        memory()
        language()
