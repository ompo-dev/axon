"""Retain teacher directions predictable from native lexical features."""
import argparse
import csv
import gzip
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import zipfile


spec = importlib.util.spec_from_file_location(
    'contrast', Path(__file__).with_name('audit-m1-contextual-contrast.py'))
contrast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contrast)
a, np, f = contrast.a, contrast.np, contrast.reader
STS15_SHA = '157863b18d286dc75d5e0c53848583206c41964cc61583e6ed429457043fdcde'


def write_model(path, weights):
    scale = float(np.abs(weights).max() / 127)
    q = np.rint(weights / scale).clip(-127, 127).astype(np.int8)
    with path.open('xb') as out:
        out.write(b'AXCT0001' + bytes.fromhex(a.SHA) +
                  struct.pack('<HHf', a.BINS, a.DIM, scale) + q.tobytes())


def normalized(s):
    return ' '.join(a.re.findall('[a-z0-9]+', s.lower()))


def prior_sentences():
    sick = Path('.axon-memory/m1-entailment-v1/SICK.zip')
    assert f.digest(sick) == 'da272af924399fc2de4889ed55383e38822c10d16c4a949a89d597d09a0b7912'
    with zipfile.ZipFile(sick) as z, z.open('SICK.txt') as stream:
        rows = csv.DictReader(io.TextIOWrapper(stream, encoding='utf8'), delimiter='\t')
        seen = {normalized(r[k]) for r in rows for k in ('sentence_A', 'sentence_B')}
    with gzip.open(a.ROOT / 'sts12-test.jsonl.gz', 'rt', encoding='utf8') as stream:
        seen.update(normalized(r[k]) for r in map(json.loads, stream) for k in ('sentence1', 'sentence2'))
    sys.path.insert(0, str(Path('.axon-memory/m1-grounded-language-20261211/arrow-cpu').resolve()))
    import pyarrow.parquet as pq
    val = Path('.axon-memory/m1-angular-digestion-v1/stsb-validation.parquet')
    assert f.digest(val) == '152de7cf1fa34ee4df1c243bd209b02ade21a1d5c4fb3b7da5240f78e4000aa9'
    seen.update(normalized(r[k]) for r in pq.read_table(val).to_pylist()
                for k in ('sentence1', 'sentence2'))
    return seen


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    assert f.digest(args.source) == STS15_SHA
    args.output.mkdir()
    fit, test, _ = a.rows()
    cache = a.ROOT / 'teacher.npz'
    with np.load(cache, allow_pickle=False) as source:
        assert source['texts'].tolist() == fit + test
        y = source['vectors'][:len(fit)].astype(float)
    assert y.shape == (len(fit), 1024) and np.isfinite(y).all()
    x = np.stack([a.feature(s) for s in fit]).astype(float)
    y -= y.mean(axis=0)
    gram = x @ x.T
    gram.flat[::len(fit) + 1] += .5
    weights = x.T @ np.linalg.solve(gram, y)
    # For ridge reduced-rank regression, choose the principal axes of
    # Y' X (X' X + lambda I)^-1 X' Y before projecting the regression weights.
    predictable = y.T @ (x @ weights)
    eigenvalues, axes = np.linalg.eigh((predictable + predictable.T) / 2)
    path = args.output / 'predictable.axct'
    write_model(path, weights @ axes[:, -a.DIM:])
    paths = {'predictable': path, 'variance': a.ROOT / 'student.axct'}
    print('freeze', f.save(args.output / 'freeze.json', dict(
        source=STS15_SHA, activations=f.digest(cache), rank=a.DIM, ridge=.5,
        artifact_sha256={k: f.digest(p) for k, p in paths.items()},
        native_sha256=f.digest(contrast.executable),
        harness_sha256=f.digest(Path(__file__)), smallest_retained=float(eigenvalues[-a.DIM]))), flush=True)
    seen = prior_sentences()
    with gzip.open(args.source, 'rt', encoding='utf8') as stream:
        rows = list(map(json.loads, stream))
    retained = [(r['sentence1'], r['sentence2'], r['score']) for r in rows
                if normalized(r['sentence1']) not in seen and normalized(r['sentence2']) not in seen]
    pairs = [(x, y) for x, y, _ in retained]
    references = [value for _, _, value in retained]
    scores = {k: contrast.native(path, pairs) for k, path in paths.items()}
    scores['lexical'] = np.array([a.feature(x) @ a.feature(y) for x, y in pairs])
    metrics = {}
    for k, values in scores.items():
        missing = ~np.isfinite(values)
        values[missing] = 0
        metrics[k] = dict(spearman=float(a.spearmanr(values, references).statistic),
                          refusals=int(missing.sum()))
    report = dict(total=len(rows), excluded=len(rows)-len(retained), pairs=len(retained),
                  scores=metrics, per_pair={k: v.tolist() for k, v in scores.items()}, gold=references)
    print(json.dumps({k: v for k, v in report.items() if k not in ('per_pair', 'gold')}), flush=True)
    print('receipt', f.save(args.output / 'results.json', report), flush=True)


if __name__ == '__main__':
    main()
