"""Transfer local differences of frozen Qwen representations into native AXCT weights.

Contrast anchors use lexical neighborhoods from SICK train and Qwen activations.
The evaluations are diagnostic replays of previously used SICK and STS12 pairs.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import struct
import subprocess


def load(file):
    spec = importlib.util.spec_from_file_location(file, Path(__file__).with_name(file + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


reader = load('audit-m1-reader-frontier')
a = load('audit-m1-contextual-assimilation')
np = a.np
executable = Path.home() / 'OneDrive/Documents/GitHub/axon/target/release/examples/contextual_tissue_probe.exe'


def student(output, teacher, queries, contrasts):
    n = len(queries)
    x = np.stack([a.feature(s) for s in queries])
    centered = teacher - teacher.mean(0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    y = centered @ vectors[:a.DIM].T
    out = {}
    np.fill_diagonal(contrasts, -np.inf)
    neighbors = np.argmax(contrasts, axis=1)
    random_neighbors = (np.arange(n) + np.random.default_rng(823174).integers(1, n, n)) % n
    for label, partner in [('lexical-contrast', neighbors), ('random-contrast', random_neighbors)]:
        dx = (x - x[partner]) * .5
        dy = (y - y[partner]) * .5
        gram = x.T @ x + dx.T @ dx
        gram.flat[::a.BINS + 1] += .5
        weights = np.linalg.solve(gram, x.T @ y + dx.T @ dy)
        scale = float(np.abs(weights).max()) / 127
        q = np.rint(weights / scale).clip(-127, 127).astype(np.int8)
        path = output / (label + '.axct')
        with path.open('xb') as stream:
            stream.write(b'AXCT0001' + bytes.fromhex(a.SHA) + struct.pack('<HHf', a.BINS, a.DIM, scale) + q.tobytes())
        out[label] = path
    return out, vectors[:a.DIM].T


def native(path, pairs):
    process = subprocess.Popen([str(executable.resolve()), str(path.resolve())],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               encoding='utf8', bufsize=1)
    try:
        assert process.stdout.readline().strip() == 'READY'
        result = []
        for x, y in pairs:
            process.stdin.write(json.dumps([x, y]) + '\n')
            process.stdin.flush()
            line = process.stdout.readline()
            assert line, process.poll()
            result.append(json.loads(line))
        return np.array(result, dtype=float)
    finally:
        if process.poll() is None:
            process.stdin.write('/exit\n')
            process.stdin.flush()
            process.wait(timeout=10)
        assert process.returncode == 0, process.stderr.read()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir()
    queries, test, pairs = a.rows()
    cache = a.ROOT / 'teacher.npz'
    model = a.ROOT / 'student.axct'
    with np.load(cache, allow_pickle=False) as source:
        assert source['texts'].tolist() == queries + test
        teacher = source['vectors']
    assert teacher.shape == (len(queries) + len(test), 1024) and np.isfinite(teacher).all()
    x = np.stack([a.feature(s) for s in queries])
    paths, basis = student(args.output, teacher[:len(queries)], queries, x @ x.T)
    paths['axon-original'] = model
    manifest = dict(teacher=a.SHA, activations=reader.digest(cache),
                    native_executable=reader.digest(executable), harness=reader.digest(Path(__file__)),
                    artifacts={label: reader.digest(path) for label, path in paths.items()})
    print('manifest', reader.save(args.output / 'manifest.json', manifest), flush=True)
    test_i = {s: i for i, s in enumerate(test)}
    vectors = a.norm((teacher[len(queries):] - teacher[:len(queries)].mean(0)) @ basis)
    sick = [(row['sentence_A'], row['sentence_B']) for row in pairs]
    similarity = [(vectors[test_i[x]] * vectors[test_i[y]]).sum() for x, y in sick]
    gold = [float(r['relatedness_score']) for r in pairs]
    replay = json.loads((a.ROOT / 'external-sts12.json').read_bytes())['records']
    sts = [(r['a'], r['b']) for r in replay]
    human = [r['gold'] for r in replay]
    lexical = [r['lexical'] for r in replay]
    def correlation(x, y):
        return float(a.spearmanr(x, y).statistic)
    summary = dict(lexical_sts12=correlation(lexical, human), sick=len(sick), sts12=len(sts), models={})
    records = {}
    for label, path in paths.items():
        in_domain = native(path, sick)
        external = native(path, sts)
        assert np.isfinite(in_domain).all() and np.isfinite(external).all()
        stats = dict(teacher_spearman=correlation(in_domain, similarity),
                     sick_gold=correlation(in_domain, gold), sts12_gold=correlation(external, human),
                     bytes=path.stat().st_size)
        summary['models'][label] = stats
        records[label] = dict(sick=in_domain.tolist(), sts12=external.tolist())
        print(label, json.dumps(stats), flush=True)
    receipt = dict(summary=summary, scores=records)
    print('receipt', reader.save(args.output / 'results.json', receipt), flush=True)


if __name__ == '__main__':
    main()
