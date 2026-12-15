"""Convert Q8_0 embeddings into one native AXDG graph and audit the conversion."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import struct
import subprocess
import tempfile
import time
from urllib.request import urlopen
import zipfile

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np
from scipy.stats import spearmanr


WORDS = 8192
DEGREE = 12
CANDIDATES = 64
RANK_BIAS = 60
SIMVERB = 'https://www.repository.cam.ac.uk/bitstreams/8b6bfa68-4256-4e2d-9d06-628748b2daea/download'
SIMVERB_HASH = 'dcd3d5a43724d4e763b9c7f7f28f3785c5cc73e79144346c3b5904c667719530'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def matches(embedding):
    neighbors = np.empty((len(embedding), CANDIDATES), dtype=np.uint16)
    for start in range(0, len(embedding), 128):
        batch = embedding[start:start+128] @ embedding.T
        batch[np.arange(len(batch)), np.arange(start, start+len(batch))] = -np.inf
        ranked = np.argpartition(-batch, CANDIDATES-1, axis=1)[:, :CANDIDATES]
        order = np.lexsort((ranked, -np.take_along_axis(batch, ranked, axis=1)), axis=1)
        neighbors[start:start+len(batch)] = np.take_along_axis(ranked, order, axis=1)
    return neighbors


def fuse(rankings):
    output = np.empty((rankings[0].shape[0], DEGREE), dtype=np.uint16)
    weight = [1/(RANK_BIAS+rank+1) for rank in range(CANDIDATES)]
    for i, rows in enumerate(zip(*rankings, strict=True)):
        score = defaultdict(float)
        for row in rows:
            for j, mass in zip(row, weight, strict=True):
                score[int(j)] += mass
        output[i] = sorted(score, key=lambda j: (-score[j], j))[:DEGREE]
    return output


def snapshot(path, source, words, edges):
    # Publish only a complete graph and refuse to overwrite an existing one.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staging = Path(directory)/'new.axdg'
        with staging.open('xb') as stream:
            stream.write(b'AXDG0001'+bytes.fromhex(source)+struct.pack('<H', len(words)))
            for word, row in zip(words, edges, strict=True):
                value = word.encode('utf-8')
                stream.write(bytes([len(value)])+value+row.astype('<u2').tobytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staging, path)


def read_graph(path):
    with path.open('rb') as stream:
        data = stream.read(4*1024*1024+1)
    if not 42 <= len(data) <= 4*1024*1024 or data[:8] != b'AXDG0001':
        raise ValueError('Unsupported AXDG graph')
    source = data[8:40].hex()
    count = struct.unpack_from('<H', data, 40)[0]
    if count <= DEGREE:
        raise ValueError('Invalid word count')
    words = []
    edges = np.empty((count, DEGREE), dtype=np.uint16)
    offset = 42
    for i in range(count):
        position = offset
        size = data[position] if position < len(data) else 0
        offset += 1 + size + 2*DEGREE
        if not 1 <= size <= 160 or offset > len(data):
            raise ValueError('Invalid AXDG record')
        word = data[position+1:position+1+size].decode('utf-8')
        row = struct.unpack_from('<12H', data, position+1+size)
        if not word.isalpha() or max(row) >= count or i in row or len(set(row)) != DEGREE:
            raise ValueError('Invalid AXDG edge')
        words.append(word)
        edges[i] = row
    if offset != len(data) or len(set(words)) != count:
        raise ValueError('Invalid AXDG vocabulary')
    return source, words, edges


def protected_extension(previous, candidate, out):
    source, old_words, old_edges = read_graph(previous)
    next_source, words, edges = read_graph(candidate)
    if source != next_source or len(words) <= len(old_words) or words[:len(old_words)] != old_words:
        raise ValueError('Expected a larger graph with the same source and stable word identifiers')
    edges[:len(old_words)] = old_edges
    snapshot(out, source, words, edges)
    return len(words), len(old_words)


def simverb_test(path):
    if path is None:
        with urlopen(SIMVERB, timeout=45) as response:
            raw = response.read(300000)
    else:
        with path.open('rb') as stream:
            raw = stream.read(300000)
    if hashlib.sha256(raw).hexdigest() != SIMVERB_HASH:
        raise ValueError('SimVerb source differs')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        lines = archive.read('data/SimVerb-3000-test.txt').decode('utf-8').splitlines()
    rows = [(x.casefold(), y.casefold(), float(score)) for x, y, _, score, *_ in map(str.split, lines)]
    if len(rows) != 3000:
        raise ValueError('Expected official SimVerb test split')
    return rows


def evaluate(exe, path, rows, expected_words):
    # The isolated process receives the executable and the graph as its only artifacts.
    with tempfile.TemporaryDirectory() as cwd:
        start = time.perf_counter()
        with subprocess.Popen([str(exe.resolve()), str(path.resolve())], cwd=cwd,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, encoding='utf-8') as process:
            inputs = ''.join(f'{a}\t{b}\n' for a, b, _ in rows)
            out, _ = process.communicate(inputs+'/exit\n', timeout=60)
            ready, *scores = out.splitlines()
        seconds = time.perf_counter()-start
    if (process.returncode != 0 or ready.split('\t')[1:] != [str(expected_words), str(path.stat().st_size)]
            or len(scores) != len(rows) or any(not s.startswith('SCORE\t') for s in scores)):
        raise ValueError(f'Invalid native graph result for {path.name}')
    values = [float(s.split('\t')[1]) for s in scores]
    return dict(spearman=float(spearmanr([r[2] for r in rows], values).statistic),
                nonzero=sum(v != 0 for v in values), elapsed_seconds=seconds,
                bytes=path.stat().st_size, sha256=digest(path))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', action='append', type=Path)
    cli.add_argument('--preserve', type=Path)
    cli.add_argument('--extend-with', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--words', type=int, default=WORDS, metavar='65..65535')
    cli.add_argument('--audit-exe', type=Path)
    cli.add_argument('--simverb-data', type=Path)
    args = cli.parse_args()
    if not CANDIDATES < args.words <= 65535:
        cli.error('--words must be between 65 and 65535')
    if args.simverb_data and args.audit_exe is None:
        cli.error('--simverb-data requires --audit-exe')
    if args.preserve or args.extend_with:
        if args.model or not args.preserve or not args.extend_with:
            cli.error('Graph extension requires --preserve and --extend-with')
        start = time.perf_counter()
        count, preserved = protected_extension(args.preserve, args.extend_with, args.out)
        report = dict(event='extended', words=count, preserved=preserved, edges=count*DEGREE,
                      bytes=args.out.stat().st_size, sha256=digest(args.out),
                      seconds=time.perf_counter()-start)
        if args.audit_exe:
            whole = simverb_test(args.simverb_data)
            _, words, _ = read_graph(args.out)
            covered, core = set(words), set(words[:preserved])
            rows = [r for r in whole if r[0] in covered and r[1] in covered]
            old_rows = [r for r in rows if r[0] in core and r[1] in core]
            report.update(simverb_total=len(whole), simverb_covered=len(rows),
                          simverb_core=len(old_rows), simverb=evaluate(args.audit_exe, args.out, rows, count),
                          simverb_retained=evaluate(args.audit_exe, args.out, old_rows, count))
        print(json.dumps(report), flush=True)
        return
    if not args.model:
        cli.error('Conversion requires --model')
    reader = runpy.run_path(str(Path(__file__).with_name('audit-m1-weight-assimilation.py')))
    start = time.perf_counter()
    sources = sorted((digest(path), path) for path in args.model)
    if len({sha for sha, _ in sources}) != len(sources):
        raise ValueError('Duplicate teacher')
    headers = [reader['inspect'](path) for _, path in sources]
    indexes = [reader['word_rows'](m['tokenizer.ggml.tokens']) for m, _, _ in headers]
    shared = set(indexes[0]).intersection(*indexes[1:])
    words = sorted(shared, key=lambda w: (sum(index[w] for index in indexes), w))[:args.words]
    if len(words) <= CANDIDATES:
        raise ValueError('Insufficient shared vocabulary for the graph')
    ranks = []
    for (sha, path), (_, tensors, base), index in zip(sources, headers, indexes, strict=True):
        embeddings = reader['normalize'](
            reader['q8_rows'](path, base, tensors['token_embd.weight'], [index[w] for w in words]))
        ranks.append(matches(embeddings))
        del embeddings
        if sha != digest(path):
            raise ValueError('Teacher changed during conversion')
    identity = sources[0][0] if len(sources) == 1 else hashlib.sha256(
        b'AXON/AXDG/RRF-v1/'+b''.join(bytes.fromhex(sha) for sha, _ in sources)).hexdigest()
    snapshot(args.out, identity, words, fuse(ranks))
    print(json.dumps(dict(event='converted', words=len(words), edges=len(words)*DEGREE,
                         bytes=args.out.stat().st_size, artifact=digest(args.out),
                         sources=[sha for sha, _ in sources], seconds=time.perf_counter()-start)), flush=True)
    if args.audit_exe is None:
        return

    # Public human ratings are first read after the native artifact is frozen.
    whole = simverb_test(args.simverb_data)
    covered = set(words)
    rows = [r for r in whole if r[0] in covered and r[1] in covered]
    random = np.random.default_rng(17458)
    reorder = random.permutation(len(words))
    shuffled = reorder[ranks[0][np.argsort(reorder), :DEGREE]]
    results = dict(fused=evaluate(args.audit_exe, args.out, rows, len(words)))
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch)
        for (sha, _), graph in zip(sources, ranks, strict=True):
            control = path/(sha+'.axdg')
            snapshot(control, sha, words, graph[:, :DEGREE])
            results[sha[:12]] = evaluate(args.audit_exe, control, rows, len(words))
        null = path/'shuffled.axdg'
        snapshot(null, sources[0][0], words, shuffled)
        results['shuffled'] = evaluate(args.audit_exe, null, rows, len(words))
    core = set(words[:WORDS])
    core_rows = [r for r in rows if r[0] in core and r[1] in core]
    core_result = evaluate(args.audit_exe, args.out, core_rows, len(words))
    print(json.dumps(dict(event='simverb_test', count=len(rows), total=len(whole),
                         source=SIMVERB_HASH, results=results, core_count=len(core_rows),
                         core_spearman=core_result['spearman'])), flush=True)

if __name__ == '__main__':
    main()
