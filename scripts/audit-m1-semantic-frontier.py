"""Paired frozen-bank SLOG diagnostics and a Qwen recipient-selection pilot."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import socket
import statistics
import subprocess
import time


def sibling(stem):
    spec = importlib.util.spec_from_file_location(stem, Path(__file__).with_name(stem + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


native = sibling('audit-m1-native-realization')
slog = native.a.e.b
llm = sibling('audit-m1-local-llm')
MODEL_SHA = '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
SEED = 991_643


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def pin(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f'{path.name} sha256 {actual}, expected {expected}')
    return actual


@contextmanager
def probe(directory, name, artifact, *args):
    process = native.Process((directory / (name + '.exe')).resolve(), artifact, *args)
    try:
        yield process
    finally:
        process.close()


def timed(query, text):
    start = time.perf_counter_ns()
    prediction = query(text)
    return prediction, (time.perf_counter_ns() - start) / 1000


def metrics_us(times):
    return dict(median_us=statistics.median(times), p95_us=sorted(times)[int(.95 * len(times))])


def run_graphs(dirs, parser, realizer, datasets):
    output = []
    with ExitStack() as stack:
        parsers = [stack.enter_context(probe(p, 'semantic_graph_probe', parser)) for p in dirs]
        rephrases = [stack.enter_context(probe(p, 'realization_probe', realizer, parser.resolve())) for p in dirs]
        for split, rows in datasets.items():
            families = defaultdict(Counter)
            graph_times = [[], []]
            realize_times = [[], []]
            for i, (text, form, family) in enumerate(rows):
                _, gold_lex, gold_edges = slog.graph(text, form)
                gold = dict(lexicon={str(k): list(v) for k, v in gold_lex.items()}, edges=[list(e) for e in sorted(gold_edges)])
                normalized = native.canon(gold)
                counts = families[family]
                counts['n'] += 1
                graphs = [None, None]
                for side in (i % 2, 1 - i % 2):
                    revision = ('base', 'new')[side]
                    engine = parsers[side]
                    graph, elapsed = timed(engine.q, text)
                    graphs[side] = graph
                    graph_times[side].append(elapsed)
                    counts[revision + '_emitted'] += graph is not None
                    counts[revision + '_correct'] += graph == gold
                    surface, elapsed = timed(rephrases[side].q, text)
                    realize_times[side].append(elapsed)
                    counts[revision + '_realized'] += surface is not None
                    if surface is not None:
                        reconstructed = native.canon(engine.q(surface))
                        counts[revision + '_retained'] += normalized is not None and reconstructed == normalized
                counts['changed'] += graphs[0] != graphs[1]
                counts['gained'] += graphs[0] != gold and graphs[1] == gold
                counts['lost'] += graphs[0] == gold and graphs[1] != gold
            totals = sum(families.values(), Counter())
            row = dict(split=split, totals=totals, families=families,
                       graph_latency=[metrics_us(t) for t in graph_times],
                       realization_latency=[metrics_us(t) for t in realize_times])
            output.append(row)
            print(json.dumps(dict(split=split, totals=totals, graph_latency=row['graph_latency'],
                                  realization_latency=row['realization_latency'])), flush=True)
    return output


def legacy_parity(dirs):
    cogs = sibling('audit-m1-cogs-graphs')
    reports = []
    artifacts = (
        ('graphs.axcg.json', 'ec20563a782a01f025711dfe50510d174a22634cb784657dbc225262c84dd3b4'),
        ('graphs-v2.axcg.json', '6fac62339169e2213bb91a5340e2083b71daa8562e597af75af0a7b4857392e6'),
    )
    rows = cogs.load('test') + cogs.load('gen')
    for name, sha in artifacts:
        model = cogs.ROOT / name
        pin(model, sha)
        with probe(dirs[0], 'semantic_graph_probe', model) as old, probe(dirs[1], 'semantic_graph_probe', model) as new:
            for text, _, _ in rows:
                if old.q(text) != new.q(text):
                    raise AssertionError(f'legacy graph mismatch ({name}): {text}')
        reports.append(dict(artifact=name, sha256=sha, identical=len(rows)))
    print(json.dumps(dict(legacy=reports)), flush=True)
    return reports


def recipient_cases(rows):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for text, form, family in rows:
        if family not in ('PP_modif_iobj', 'RC_modif_iobj', 'RC_iobj_extracted'):
            continue
        words, lexicon, edges = slog.graph(text, form)
        recipients = [(src, dst) for src, role, dst in sorted(edges) if role == 'recipient']
        if len(recipients) != 1:
            continue
        predicate, recipient = recipients[0]
        nouns = sorted(i for i, (kind, _) in lexicon.items() if kind in ('N', 'P') and i != recipient)
        nouns = list({words[i].casefold(): i for i in nouns if words[i].casefold() != words[recipient].casefold()}.values())
        if len(nouns) < 3:
            continue
        choices = [recipient, *rng.sample(nouns, 3)]
        groups[family].append(dict(text=text, family=family, predicate=predicate, choices=choices))
    families = ('PP_modif_iobj', 'RC_modif_iobj', 'RC_iobj_extracted')
    cases = []
    for family in families:
        slots = list(range(4)) * 6
        rng.shuffle(slots)
        for case, slot in zip(rng.sample(groups[family], 24), slots):
            choices = case['choices']
            choices.insert(slot, choices.pop(0))
            case['correct'] = 'ABCD'[slot]
            cases.append(case)
    rng.shuffle(cases)
    return cases


def native_choice(graph, case):
    if graph is None:
        return None
    targets = [y for x, r, y in graph['edges'] if x == case['predicate'] and r == 'recipient']
    if len(targets) == 1 and targets[0] in case['choices']:
        return 'ABCD'[case['choices'].index(targets[0])]
    return None


def make_prompt(case):
    words = case['text'].split()
    options = '\n'.join(f'{label}. {words[i]}' for label, i in zip('ABCD', case['choices']))
    words[case['predicate']] = '[' + words[case['predicate']] + ']'
    return ('<|im_start|>system\nResolve the recipient of the marked event. Reply with a single choice letter.<|im_end|>\n'
            '<|im_start|>user\nWhich person or entity receives something in the event marked in brackets?\n'
            + ' '.join(words) + '\n' + options + '\nAnswer A, B, C, or D.<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')


def qwen_pilot(dirs, parser, cases, server, model, destination):
    memory = {}
    for directory, revision in zip(dirs, ('base', 'new')):
        with probe(directory, 'semantic_graph_probe', parser) as process:
            for case in cases:
                start = time.perf_counter_ns()
                case[revision] = native_choice(process.q(case['text']), case)
                case[revision + '_us'] = (time.perf_counter_ns() - start) / 1000
            memory[revision] = llm.audit.ram(process.p.pid)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [str(server.resolve()), '-m', str(model.resolve()), '--host', '127.0.0.1',
               '--port', str(port), '-ngl', '0', '-t', '4', '-tb', '4', '-c', '2048', '-np', '1']
    with (destination / 'qwen.log').open('xb') as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError('Qwen server exited before ready')
                try:
                    if llm.request(port, 'health').get('status') == 'ok':
                        break
                except OSError:
                    pass
                time.sleep(.25)
            else:
                raise TimeoutError('Qwen server startup')
            for i, case in enumerate(cases, 1):
                start = time.perf_counter_ns()
                value = llm.request(port, 'completion', dict(prompt=make_prompt(case), n_predict=4,
                                    cache_prompt=True, temperature=0,
                                    grammar='root ::= [ ]? [ABCD]'))['content'].strip()
                case['qwen_us'] = (time.perf_counter_ns() - start) / 1000
                case['qwen'] = value if value in ('A', 'B', 'C', 'D') else None
                if i % 24 == 0:
                    print(f'Qwen {i}/{len(cases)}', flush=True)
            memory['qwen'] = llm.audit.ram(process.pid)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
    summary = {}
    for revision in ('base', 'new', 'qwen'):
        grouped = defaultdict(Counter)
        for case in cases:
            result = grouped[case['family']]
            result['n'] += 1
            result['correct'] += case[revision] == case['correct']
            result['answered'] += case[revision] is not None
        summary[revision] = dict(totals=sum(grouped.values(), Counter()), families=grouped,
                                 **metrics_us([c[revision + '_us'] for c in cases]), **memory[revision])
    print(json.dumps(dict(qwen_pilot=summary)), flush=True)
    return dict(summary=summary, records=cases)


def write_json(path, data):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, separators=(',', ':'))
        handle.write('\n')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--baseline', type=Path, required=True)
    cli.add_argument('--candidate', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--qwen', action='store_true')
    args = cli.parse_args()
    dirs = args.baseline, args.candidate
    parser = slog.ROOT / 'graphs-v4.axcg.json'
    realizer = slog.ROOT / 'realizer.axrl.json'
    manifest = dict(parser=pin(parser, '8279368694236b35c609e3ebcc175a2a36212578455759827eb42abc504aab37'),
                    realizer=pin(realizer, '28a544ef4b4cf5291eb85ed90d07c7cd8d627394e7a103835ee2946f807c932b'),
                    script=digest(Path(__file__)), seed=SEED, executables={})
    for revision, directory in zip(('base', 'new'), dirs):
        manifest['executables'][revision] = {name: digest(directory / (name + '.exe'))
                                             for name in ('semantic_graph_probe', 'realization_probe')}
    datasets = dict(test=slog.read('test'), gen=slog.read('generalization_sets.zip'))
    if args.qwen:
        cases = recipient_cases(datasets['gen'])
        server = next((llm.ROOT / 'llama').rglob('llama-server.exe'))
        model = llm.ROOT / 'Qwen3-0.6B-Q8_0.gguf'
        manifest['qwen'] = dict(model=pin(model, MODEL_SHA), executable=digest(server),
                                threads=4, context=2048, thinking=False, temperature=0,
                                cases=cases)
    args.output.mkdir()
    write_json(args.output / 'manifest.json', manifest)
    graphs = run_graphs(dirs, parser, realizer, datasets)
    write_json(args.output / 'graphs.json', dict(results=graphs, legacy=legacy_parity(dirs)))
    if args.qwen:
        write_json(args.output / 'recipient.json', qwen_pilot(dirs, parser, cases, server, model, args.output))


if __name__ == '__main__':
    main()
