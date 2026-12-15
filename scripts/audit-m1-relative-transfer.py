"""Test recipient relatives moved onto subjects and used in full-graph questions."""

import argparse
from collections import Counter
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import random


spec = importlib.util.spec_from_file_location('frontier', Path(__file__).with_name('audit-m1-semantic-frontier.py'))
frontier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frontier)
SEED = 602_491


def cases():
    train = {text for text, _, _ in frontier.slog.read('train')}
    pool = []
    seen = set()
    for text, lf, family in frontier.slog.read('generalization_sets.zip'):
        if family != 'RC_iobj_extracted' or text in seen:
            continue
        words, lex, edges = frontier.slog.graph(text, lf)
        roots = set(lex) - {y for _, _, y in edges if y >= 0}
        if len(roots) != 1:
            continue
        root = next(iter(roots))
        roles = {role: y for x, role, y in edges if x == root and y >= 0}
        if set(roles) != {'agent', 'theme'} or root not in (1, 2):
            continue
        agent, head = roles['agent'], roles['theme']
        if agent != root - 1 or head != root + 2 or words[head + 1] != 'that' or words[-2:] != ['to', '.']:
            continue
        order = list(range(root + 1, len(words) - 1)) + [root, *range(root), len(words) - 1]
        ids = {old: new for new, old in enumerate(order)}
        surface = [words[i] for i in order]
        surface[0] = surface[0].capitalize()
        if root == 2:
            surface[ids[0]] = surface[ids[0]].lower()
        moved = ' '.join(surface)
        question = 'Who ' + ' '.join(words[root:-1]) + '?'
        if moved in train or question.removesuffix('?') + ' ?' in train:
            continue
        moved_edges = []
        for x, role, y in edges:
            if x == root and role == 'agent':
                y = head
            elif x == root and role == 'theme':
                y = agent
            moved_edges.append((ids[x], role, -1 if y < 0 else ids[y]))
        target = dict(lexicon={str(ids[i]): list(value) for i, value in lex.items()},
                      edges=[list(e) for e in sorted(moved_edges)])
        pool.append(dict(original=text, moved=moved, target=target, question=question,
                         answer=lex[agent][1], answer_index=agent))
        seen.add(text)
    return random.Random(SEED).sample(pool, 128)


def run(directory, parser, realizer, samples):
    totals = Counter(n=len(samples))
    records = []
    with ExitStack() as stack:
        parse = stack.enter_context(frontier.probe(directory, 'semantic_graph_probe', parser))
        bind = stack.enter_context(frontier.probe(directory, 'semantic_graph_probe', parser, '--bind'))
        checked = stack.enter_context(frontier.probe(directory, 'realization_probe', realizer, parser.resolve()))
        for case in samples:
            graph = parse.q(case['moved'])
            surface = checked.q(case['moved'])
            result = bind.q(json.dumps(dict(statement=case['original'], question=case['question'])))
            canonical = frontier.native.canon(case['target'])
            realized = frontier.native.canon(parse.q(surface)) if surface is not None else None
            row = dict(moved_exact=graph == case['target'], moved_emitted=graph is not None,
                       realized_exact=canonical is not None and realized == canonical,
                       realized_emitted=surface is not None, question_answered=result is not None,
                       question_correct=result is not None and result['position'] == case['answer_index']
                       and result['lemma'] == case['answer'])
            records.append(row)
            totals.update(row)
    return dict(totals=totals, results=records)


def integrated(directory, parser, realizer, samples, output):
    session = frontier.sibling('audit-m1-integrated-session')
    session.EXE = (directory / 'integrated_session_probe.exe').resolve()
    os.environ['AXON_GRAPH_PATH'] = str(parser.resolve())
    os.environ['AXON_REALIZER_PATH'] = str(realizer.resolve())
    totals = Counter(n=len(samples))
    process = session.Process(scope=9999)
    try:
        for i, case in enumerate(samples):
            q = case['question']
            assert process.q('reset') == {'ok': True}
            process.observe('relative', case['original'], speaker='author')
            answer = process.ask(q, speaker='author', k=1)
            totals['answered'] += answer['kind'] == 'graph_reported'
            totals['correct'] += (answer['kind'] == 'graph_reported' and answer['value'] == case['answer']
                                  and answer['reports'][0][0]['id'] == 'relative')
            assert process.ask(q, scope=2, k=1)['kind'] != 'graph_reported'
            assert process.ask(q, speaker='other', k=1)['kind'] != 'graph_reported'
            totals['isolation'] += 2
            if i % 16 == 0:
                snapshot = output / f'snapshot-{i:03}.json'
                frontier.write_json(snapshot, process.q('snapshot'))
                process.close()
                process = session.Process(snapshot=snapshot, scope=9999)
                assert process.ask(q, speaker='author', k=1) == answer
                totals['restored'] += 1
            assert process.q('revise', id='relative', text='Evelyn liked the clock.') == {'ok': True}
            assert process.ask(q, speaker='author', k=1)['kind'] != 'graph_reported'
            assert process.q('retract', id='relative') == {'ok': True}
            assert process.ask(q, speaker='author', k=1)['kind'] != 'graph_reported'
            totals['mutation'] += 2
    finally:
        process.close()
    return totals


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--baseline', type=Path, required=True)
    cli.add_argument('--candidate', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--integrated', action='store_true')
    args = cli.parse_args()
    samples = cases()
    parser = frontier.slog.ROOT / 'graphs-v4.axcg.json'
    realizer = frontier.slog.ROOT / 'realizer.axrl.json'
    manifest = dict(seed=SEED, cases=samples, script=frontier.digest(Path(__file__)),
                    parser=frontier.digest(parser), realizer=frontier.digest(realizer), executables={})
    for revision, directory in (('base', args.baseline), ('new', args.candidate)):
        manifest['executables'][revision] = {name: frontier.digest(directory / (name + '.exe'))
                                             for name in ('semantic_graph_probe', 'realization_probe')}
    if args.integrated:
        manifest['executables']['new']['integrated_session_probe'] = frontier.digest(args.candidate / 'integrated_session_probe.exe')
    args.output.mkdir()
    frontier.write_json(args.output / 'manifest.json', manifest)
    if args.integrated:
        totals = integrated(args.candidate, parser, realizer, samples, args.output)
        frontier.write_json(args.output / 'integrated.json', totals)
        print(json.dumps(dict(integrated=totals)), flush=True)
        return
    results = {revision: run(directory, parser, realizer, samples) for revision, directory in
               (('base', args.baseline), ('new', args.candidate))}
    frontier.write_json(args.output / 'results.json', results)
    print(json.dumps({revision: row['totals'] for revision, row in results.items()}), flush=True)


if __name__ == '__main__':
    main()
