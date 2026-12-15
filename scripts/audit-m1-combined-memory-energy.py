"""Compare scoped memory on identical answers using the Windows package counter."""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(process):
    for scope in range(1, 5):
        for i in range(128):
            process.observe(f'd{scope}-{i}', f'Audit dockmarker{i} lists value batch{i+scope}.',
                            session=scope, speaker='alice')
        process.observe(f'frame{scope}', 'Acme is based in Porto Alegre.', scope, 'alice')
        process.observe(f'graph{scope}', 'Evelyn liked the clock.', scope, 'alice')
        process.observe(f'other{scope}', 'Evelyn liked the cake.', scope, 'bob')


def queries():
    for scope in (1, 2, 3, 4):
        yield scope, 'alice', 'What is the dockmarker17 value?', 'evidence'
        yield scope, 'alice', 'Acme is based in [mask]', 'reported'
        yield scope, 'alice', 'What did Evelyn like?', 'graph_reported'
        yield scope, '', 'What did Evelyn like?', 'clarification'


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    out = cli.parse_args().output
    out.mkdir()
    energy = load('audit-m1-recipient-energy')
    native = load('audit-m1-integrated-session')
    graph = Path('.axon-memory/m1-slog-v1/graphs-v4.axcg.json').resolve()
    graph_hash = hashlib.sha256(graph.read_bytes()).hexdigest()
    assert graph_hash == '8279368694236b35c609e3ebcc175a2a36212578455759827eb42abc504aab37'
    frames = out / 'frames.json'
    frame_hash = save(frames, [[['@', 'is', 'based', 'in', '[mask]'], 'base', 4]])
    os.environ.update(AXON_GRAPH_PATH=str(graph), AXON_FRAME_PATH=str(frames.resolve()),
                      AXON_EVIDENCE_ARBITRATION='1', AXON_PARALLEL_HYPOTHESES='0',
                      AXON_PATH_MODE='off', AXON_CONTEXTUAL_MEMORY='0')
    os.environ.pop('AXON_SPAN_READER_PATH', None)
    orders = [('base', 'combined'), ('combined', 'base'), ('base', 'combined')]
    rounds = 256
    cases = list(queries())
    binary_hash = hashlib.sha256(native.EXE.read_bytes()).hexdigest()
    save(out / 'manifest.json', dict(graph=graph_hash, frame=frame_hash, probe=binary_hash,
                                    rounds=rounds, orders=orders, inputs=cases))
    results = []
    with ExitStack() as stack:
        sessions = {}
        for mode in ('base', 'combined'):
            enabled = '1' if mode == 'combined' else '0'
            os.environ.update(AXON_INDEXED_FRAMES=enabled, AXON_SCOPED_RETRIEVAL_CACHE=enabled)
            session = native.Process(scope=9999)
            stack.callback(session.close)
            fixture(session)
            sessions[mode] = session
        expected = []
        for scope, actor, question, kind in cases:
            answer = sessions['base'].ask(question, scope=scope, speaker=actor, k=1)
            assert answer['kind'] == kind
            assert answer == sessions['combined'].ask(question, scope=scope, speaker=actor, k=1)
            expected.append(answer)
        save(out / 'expected.json', expected)
        sample = stack.enter_context(energy.meter())
        for run, order in enumerate(orders):
            for mode in order:
                session = sessions[mode]
                def workload():
                    correct = 0
                    for _ in range(rounds):
                        for (scope, actor, question, _), answer in zip(cases, expected, strict=True):
                            got = session.ask(question, scope=scope, speaker=actor, k=1)
                            correct += got == answer
                    return correct
                row = dict(run=run, mode=mode, **energy.measure(sample, workload, len(cases)*rounds))
                assert row['correct'] == row['queries'], row
                results.append(row)
                print(json.dumps(row), flush=True)
    summary = {mode: dict(energy_counter_per_query=statistics.median(
                                r['energy_counter_per_query'] for r in results if r['mode'] == mode),
                          throughput=statistics.median(r['queries']/r['wall_seconds']
                                                      for r in results if r['mode'] == mode))
               for mode in ('base', 'combined')}
    print(json.dumps(summary), flush=True)
    print('receipt', save(out / 'results.json', dict(summary=summary, blocks=results)), flush=True)


if __name__ == '__main__':
    main()
