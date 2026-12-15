"""Match ranked evidence before and after enabling bounded scoped index reuse."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time


spec = importlib.util.spec_from_file_location(
    'integrated', Path(__file__).with_name('audit-m1-integrated-session.py'))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def run(enabled, repetitions):
    os.environ['AXON_EVIDENCE_ARBITRATION'] = '1'
    os.environ['AXON_SCOPED_RETRIEVAL_CACHE'] = '1' if enabled else '0'
    os.environ['AXON_PATH_MODE'] = 'off'
    p = a.Process(scope=9999)
    try:
        for session in range(1, 6):
            for index in range(160):
                p.observe(f'{session}-{index}',
                          f'Source {session} lists auditpoint{index} with approved value b{index*81+session}.',
                          session=session, speaker=f'author-{session}')
        receipts, times = [], []
        for i in range(repetitions):
            scope = i % 4 + 1
            number = i * 29 % 160
            question = f'Where is auditpoint{number} recorded?'
            start = time.perf_counter_ns()
            r = p.ask(question, scope=scope, speaker=f'author-{scope}', k=3)
            times.append((time.perf_counter_ns() - start) / 1000)
            assert r['kind'] == 'evidence'
            assert all(t['session'] == scope and t['speaker'] == f'author-{scope}' for t in r['turns'])
            assert r['turns'][0]['id'] == f'{scope}-{number}', r
            receipts.append(r)
        builds = p.q('stats')['index_builds']
        memory = a.ram(p.p.pid)
        q = 'Where is auditpoint12 recorded?'
        def ask(scope):
            return p.ask(q, scope=scope, speaker=f'author-{scope}', k=3)
        # Loading scope 5 evicts the least-recent of the four scoped views.
        ask(5)
        before = p.q('stats')['index_builds']
        ask(1)
        assert p.q('stats')['index_builds'] == before + 1
        for scope in (1, 2, 3, 4):
            ask(scope)
        assert p.q('revise', id='1-12', text='Changed auditpoint12 value answer-new.')['ok']
        before = p.q('stats')['index_builds']
        other = ask(2)
        if enabled:
            assert p.q('stats')['index_builds'] == before
        assert all(t['session'] == 2 for t in other['turns'])
        assert 'answer-new' in ask(1)['turns'][0]['text']
        assert p.q('retract', id='1-12')['ok']
        assert all(t['id'] != '1-12' for t in ask(1).get('turns', []))
        return receipts, dict(builds=builds, median_us=statistics.median(times),
                              p95_us=sorted(times)[(len(times)*95 + 99)//100-1], **memory)
    finally:
        p.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', required=True, type=Path)
    out = cli.parse_args().output
    summary = []
    for order in [(False, True), (True, False), (False, True)]:
        results = {}
        for enabled in order:
            records, metrics = run(enabled, 256)
            results[enabled] = records
            summary.append(dict(enabled=enabled, order=order, **metrics))
            print(json.dumps(summary[-1]), flush=True)
        assert results[False] == results[True]
    with out.open('x', encoding='utf8') as f:
        json.dump(dict(identical_rankings=768, runs=summary), f, separators=(',', ':'))


if __name__ == '__main__':
    main()
