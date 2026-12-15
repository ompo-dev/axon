"""Compare GF(2) learners with the same prequential and restart accounting."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys


BASE = '147f31f6fb644419cbc0e1964bd07b2ddf149647'
MODULE = Path('src/cognitive_parity_growth.rs')
PROBE = Path('examples/structure_growth_probe.rs')
ROUNDS = 5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(directory, source):
    directory.mkdir()
    module = directory / 'cognitive_parity_growth.rs'
    module.write_bytes(source)
    probe = PROBE.read_text(encoding='utf-8')
    random = 'struct Random' + probe.split('struct Random', 1)[1].split('fn main()', 1)[0]
    experiment = 'fn parity16(' + probe.split('fn parity16(', 1)[1].split('fn frontier5()', 1)[0]
    driver = directory / 'main.rs'
    driver.write_text(
        'extern crate self as axon_uic;\n'
        'mod cognitive_hierarchy { #[derive(Debug)] pub enum Failure { Invalid } }\n'
        'pub mod cognitive_parity_growth;\n'
        'use std::time::Instant;\n'
        'fn main() { parity16(std::env::args().any(|v| v == "--fresh")); }\n'
        + random + experiment,
        encoding='utf-8',
    )
    name = 'parity.exe' if sys.platform == 'win32' else 'parity'
    executable = directory / name
    subprocess.run(['rustc', '--edition=2024', '-C', 'opt-level=3', str(driver), '-o', str(executable)], check=True)
    return executable, dict(module=digest(module), executable=digest(executable), driver=digest(driver))


def run(executable, fresh):
    command = [str(executable)] + (['--fresh'] if fresh else [])
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    if len(rows) != 12:
        raise AssertionError('missing parity conditions')
    return rows


def campaign(baseline, candidate):
    all_rows = []
    summary = []
    executables = (baseline, candidate)
    for fresh in (False, True):
        for trial in range(ROUNDS):
            for side in (trial % 2, 1 - trial % 2):
                label = ('base', 'new')[side]
                for row in run(executables[side], fresh):
                    all_rows.append(dict(trial=trial, revision=label, fresh=fresh, **row))
        for arity in (6, 12, 16, 0):
            for noise in (0, 2, 5):
                measurements = dict(fresh=fresh, arity=arity, noise=noise)
                for revision in ('base', 'new'):
                    records = [{k: v for k, v in row.items() if k not in ('trial', 'revision', 'fresh')}
                               for row in all_rows if row['fresh'] == fresh and row['revision'] == revision
                               and row['arity'] == arity and row['noise'] == noise]
                    times = [row.pop('ms') for row in records]
                    if len(records) != ROUNDS or any(r != records[0] for r in records):
                        raise AssertionError('non-timing parity results differed across repetitions')
                    measurements[revision] = dict(records[0], median_ms=statistics.median(times))
                summary.append(measurements)
                print(json.dumps(measurements), flush=True)
    return summary, all_rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    destination = args.output.resolve()
    destination.mkdir()
    original = subprocess.check_output(['git', 'show', f'{BASE}:{MODULE.as_posix()}'])
    old, old_hashes = build(destination / 'base', original)
    new, new_hashes = build(destination / 'new', MODULE.read_bytes())
    manifest = dict(base_commit=BASE, base=old_hashes, new=new_hashes, probe=digest(PROBE),
                    auditor=digest(Path(__file__)), rounds=ROUNDS,
                    rustc=subprocess.check_output(['rustc', '--version'], text=True).strip())
    with (destination / 'manifest.json').open('x', encoding='utf-8') as handle:
        json.dump(manifest, handle, separators=(',', ':'))
    summary, all_rows = campaign(old, new)
    with (destination / 'parity.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(summary=summary, records=all_rows), handle, separators=(',', ':'))


if __name__ == '__main__':
    main()
