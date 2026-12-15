"""Factorially compare reader width and averaging on the consumed ROPES split."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys


spec = importlib.util.spec_from_file_location(
    'domain', Path(__file__).with_name('audit-m1-ropes-domain-learning.py'))
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--prior', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir()
    f = d.a.a
    manifest_path = args.prior / 'frozen.json'
    prior = json.loads(manifest_path.read_bytes())
    history = json.loads((args.prior / 'results.json').read_bytes())
    path = args.prior / 'train.parquet'
    assert f.digest(path) == d.SHA
    sys.path.insert(0, str(d.a.SOURCE / '.axon-memory/m1-grounded-language-20261211/arrow-cpu'))
    import pyarrow.parquet as pq
    by_id = {r['id']: r for r in pq.read_table(path).to_pylist()}
    fit = [d.row(by_id[k], 'full') for k in prior['fit_ids']]
    held = [d.row(by_id[r['id']], 'full') for r in history['records']['full']]
    assert len(fit) == 4096 and len(held) == 1024
    assert not {r['story'] for r in fit} & {r['story'] for r in held}
    modes = ('anchored', 'averaged', 'extended', 'extended-averaged')
    d.a.ROOT = args.output
    artifacts = {mode: d.a.fit(mode, fit) for mode in modes}
    print('freeze', f.save(args.output / 'frozen.json', dict(
        source=f.digest(path), prior=f.digest(manifest_path), binary=f.digest(f.coqa.EXE),
        script=f.digest(Path(__file__)), fit=len(fit), evaluated=len(held), artifacts=artifacts)), flush=True)
    old_model = args.prior / 'full.axsr'
    assert f.digest(old_model) == prior['models']['full']['sha256']
    replay, baseline = d.evaluate('replay', held, old_model)
    assert [(r['id'], r['answer']) for r in replay] == [(r['id'], r['answer']) for r in history['records']['full']]
    records = {}
    summary = {}
    for mode in modes:
        model = args.output / (mode + '.axsr')
        assert f.digest(model) == artifacts[mode]['sha256']
        records[mode], summary[mode] = d.evaluate(mode, held, model)
        print(json.dumps(dict(mode=mode, **summary[mode])), flush=True)
    print('receipt', f.save(args.output / 'results.json', dict(
        historical_parity=len(replay), historical=baseline, summary=summary, records=records)), flush=True)


if __name__ == '__main__':
    main()
