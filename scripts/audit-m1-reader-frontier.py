"""Compare native readers on CoQA and an external QuAC sample.

CoQA is a consumed diagnostic. QuAC uses disjoint selected articles and
multiple reference answers. Training and threshold selection use CoQA only.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re
import socket
import statistics
import subprocess
import time


def load(file):
    path = Path(__file__).with_name(file + '.py')
    spec = importlib.util.spec_from_file_location(file, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


coqa = load('audit-m1-coqa-reader')
contextual = load('audit-m1-coqa-contextual')
llm = load('audit-m1-local-llm')
SOURCE_SHA = '09e622916280ba04c9352acb1bc5bbe80f11a2598f6f34e934c51d9e6570f378'
MODEL_SHA = '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
SEED = 317092
TEACHER_SETTINGS = dict(n_predict=36, temperature=0, cache_prompt=True,
                        stop=['<|im_end|>'], seed=SEED)


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(',', ':'))
    return digest(path)


def fit_anchored(checkpoint, train):
    process = coqa.Process.__new__(coqa.Process)
    process.p = subprocess.Popen([str(coqa.EXE), str(checkpoint.resolve()), '--anchored'],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, encoding='utf8', bufsize=1)
    assert process.p.stdout.readline().strip() == 'READY'
    try:
        for epoch in range(3):
            rows = train.copy()
            random.Random(74111 + epoch).shuffle(rows)
            for row in rows:
                answer = row['answer']
                label = coqa.norm(answer)
                if label not in (['yes'], ['no']):
                    process.q('learn', question=row['question'], history=row['history'],
                              text=row['text'], answer=None if label == ['unknown'] else answer)
        assert process.q('save') == {'ok': True}
    finally:
        process.close()


def normalize(text):
    return ' '.join(re.findall(r'[^\W_]+', text.casefold()))


def external(data, coqa_stories):
    pt = Path('.axon-memory/m1-grounded-language-20261211')
    earlier_titles = set()
    for f in ('train.json', 'dev.json'):
        earlier_titles.update(normalize(a.get('title', '')) for a in json.loads((pt / f).read_bytes())['data'])
    coqa_texts = {normalize(story['story']) for story in coqa_stories}
    pool = []
    for article in data['data']:
        if normalize(article['title']) in earlier_titles:
            continue
        for para in article['paragraphs']:
            text = para['context'].removesuffix('CANNOTANSWER').rstrip()
            if not text or normalize(text) in coqa_texts:
                continue
            questions = para['qas']
            for i, row in enumerate(questions):
                references = [a['text'] for a in row['answers']]
                impossible = references.count('CANNOTANSWER') * 2 >= len(references)
                references = ['unknown'] if impossible else [a for a in references if a != 'CANNOTANSWER']
                assert references
                pool.append(dict(id=row['id'], story=article['title'], text=text,
                                 question=row['question'], turn=i + 1, domain='wikipedia',
                                 history=' '.join(q['question'] for q in questions[max(0, i - 2):i]),
                                 answer=references[0], references=references, impossible=impossible))
    # At most four rows per article within each stratum.
    sample = []
    for impossible in (False, True):
        counts = defaultdict(int)
        chosen = []
        for row in sorted(pool, key=lambda r: hashlib.sha256(f"{SEED}:{r['id']}".encode()).digest()):
            if row['impossible'] == impossible and counts[row['story']] < 4:
                chosen.append(row)
                counts[row['story']] += 1
                if len(chosen) == 64:
                    break
        assert len(chosen) == 64, len(chosen)
        sample.extend(chosen)
    random.Random(SEED).shuffle(sample)
    return sample


@contextmanager
def teacher(output):
    weight = llm.ROOT / 'Qwen3-0.6B-Q8_0.gguf'
    assert digest(weight) == MODEL_SHA
    exe = next((llm.ROOT / 'llama').rglob('llama-server.exe'))
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    with (output / 'qwen.log').open('x', encoding='utf8') as log:
        p = subprocess.Popen([str(exe.resolve()), '-m', str(weight.resolve()), '--host',
                              '127.0.0.1', '--port', str(port), '-ngl', '0', '-t', '4',
                              '-tb', '4', '-c', '4096', '-np', '1'], stdout=log, stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None:
                    raise RuntimeError('llama-server exited during startup')
                try:
                    if llm.request(port, 'health').get('status') == 'ok':
                        break
                except OSError:
                    pass
                time.sleep(.25)
            else:
                raise RuntimeError('llama-server health timeout')
            yield port
        finally:
            p.terminate()
            p.wait(timeout=15)


def qwen_prompt(row):
    return ('<|im_start|>system\nUsing only the passage, give the shortest supported answer. '
            'If the passage does not answer the question, say unknown.<|im_end|>\n'
            '<|im_start|>user\nPassage:\n' + row['text'] + '\nPrevious questions:\n' +
            row['history'] + '\nCurrent question: ' + row['question'] +
            '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[r['mode'], r['split'], 'all'].append(r)
        if r['split'] == 'quac':
            groups[r['mode'], r['split'], 'impossible' if r['impossible'] else 'answerable'].append(r)
    return [dict(mode=mode, split=split, family=family, n=len(rs),
                 exact=sum(r['exact'] for r in rs), f1=statistics.mean(r['f1'] for r in rs),
                 emitted=sum(r['emitted'] for r in rs),
                 wrong_emitted=sum(r['emitted'] and not r['exact'] for r in rs),
                 median_us=statistics.median(r['us'] for r in rs),
                 p95_us=sorted(r['us'] for r in rs)[(95 * len(rs) + 99) // 100 - 1])
            for (mode, split, family), rs in groups.items()]


def scored(mode, split, row, answer, us, **detail):
    references = row.get('references', [row['answer']])
    scores = [coqa.measure(answer, r) for r in references]
    return dict(mode=mode, split=split, id=row.get('id', f"{row['story']}:{row.get('turn')}"),
                story=row['story'], references=references, answer=answer, exact=max(x for x, _ in scores),
                f1=max(y for _, y in scores), emitted=coqa.norm(answer) != ['unknown'],
                impossible=row.get('impossible'), us=us, **detail)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--source', type=Path, required=True)
    cli.add_argument('--native-only', action='store_true')
    cli.add_argument('--native-from', type=Path,
                     help='Reuse the manifest and native predictions from a finished native-only run')
    cli.add_argument('--prior-qwen', type=Path,
                     help='Reuse successful raw completions from a previous matching run')
    args = cli.parse_args()
    assert digest(args.source) == SOURCE_SHA
    args.output.mkdir()
    source_train, source_dev = coqa.load('train'), coqa.load('validation')
    dev = coqa.unique(source_dev)
    dev_keys = {coqa.key(r) for r in dev}
    train = [r for r in coqa.unique(source_train) if coqa.key(r) not in dev_keys]
    fit, cal = map(lambda r: list(coqa.questions(r)), (train[:256], train[256:320]))
    test = list(coqa.questions(dev[96:]))
    old32 = sorted(test, key=lambda r: hashlib.sha256(f"{r['story']}:{r['turn']}".encode()).digest())[:32]
    reserve = external(json.loads(args.source.read_bytes()), source_train + source_dev)
    old = coqa.ROOT / 'local-context.axsr'
    new = args.output / 'anchored.axsr'
    if args.native_from:
        prior = args.native_from
        manifest = json.loads((prior / 'manifest.json').read_bytes())
        expected = [(r['id'], hashlib.sha256((r['text'] + '\0' + r['question']).encode()).hexdigest()) for r in reserve]
        assert expected == [(r['id'], r['input_sha256']) for r in manifest['external']]
        assert manifest['source'] == SOURCE_SHA and manifest['weights'] == MODEL_SHA
        assert manifest['teacher'] == TEACHER_SETTINGS
        assert manifest['teacher_prompt_sha'] == hashlib.sha256(qwen_prompt(old32[0]).encode()).hexdigest()
        native_path = prior / 'native-results.json'
        manifest['native_results_sha256'] = digest(native_path)
        records = json.loads(native_path.read_bytes())['records']
        print('manifest', save(args.output / 'manifest.json', manifest), flush=True)
    else:
        fit_anchored(new, fit)
        settings = {}
        for name, checkpoint in [('axon-v2', old), ('axon-v3', new)]:
            proc = coqa.Process(checkpoint)
            try:
                settings[name] = contextual.calibration(coqa.infer(proc, cal, True))
            finally:
                proc.close()
        manifest = dict(seed=SEED, source=SOURCE_SHA, weights=MODEL_SHA, teacher=TEACHER_SETTINGS,
                        teacher_prompt_sha=hashlib.sha256(qwen_prompt(old32[0]).encode()).hexdigest(),
                        reader_binary=digest(coqa.EXE), harness=digest(Path(__file__)),
                        artifacts={str(p): digest(p) for p in (old, new)}, calibration=settings,
                        fit_stories=[coqa.key(r) for r in train[:256]],
                        calibration_stories=[coqa.key(r) for r in train[256:320]],
                        external=[dict(id=r['id'], title=r['story'],
                                       input_sha256=hashlib.sha256((r['text'] + '\0' + r['question']).encode()).hexdigest())
                                  for r in reserve])
        print('manifest', save(args.output / 'manifest.json', manifest), flush=True)
        records = []
        for mode, checkpoint in [('axon-v2', old), ('axon-v3', new)]:
            utility, selective = settings[mode]
            proc = coqa.Process(checkpoint)
            try:
                for split, rows in [('coqa', test), ('coqa32', old32), ('quac', reserve)]:
                    predictions = coqa.infer(proc, rows, True)
                    for row, pred in zip(rows, predictions, strict=True):
                        p = pred['proposal']
                        for suffix, threshold in [('', utility), ('-selective', selective)]:
                            answer = p['text'] if p and p['margin'] > threshold else 'unknown'
                            records.append(scored(mode + suffix, split, row, answer, pred['us'], proposal=p))
                print(mode, json.dumps([v for v in summarize(records) if v['mode'] == mode]), flush=True)
            finally:
                proc.close()
        print('native receipt', save(args.output / 'native-results.json', dict(summary=summarize(records), records=records)), flush=True)
    if args.native_only:
        return
    prior_scores = {}
    if args.prior_qwen:
        prior = args.prior_qwen
        previous = json.loads((prior / 'manifest.json').read_bytes())
        for key in ('source', 'weights', 'teacher', 'teacher_prompt_sha', 'external'):
            assert manifest[key] == previous[key], key
        prior_scores = {(r['split'], r['id']): r
                        for r in map(json.loads, (prior / 'qwen-raw.jsonl').read_bytes().splitlines())}
    with teacher(args.output) as port, (args.output / 'qwen-raw.jsonl').open('x', encoding='utf8') as raw:
        for split, rows in [('coqa32', old32), ('quac', reserve)]:
            for index, row in enumerate(rows, 1):
                identity = (split, row.get('id', f"{row['story']}:{row.get('turn')}"))
                if identity in prior_scores:
                    record = prior_scores[identity]
                    assert record['references'] == row.get('references', [row['answer']])
                else:
                    start = time.perf_counter_ns()
                    response = llm.request(port, 'completion', dict(TEACHER_SETTINGS, prompt=qwen_prompt(row)))
                    us = (time.perf_counter_ns() - start) / 1000
                    answer = response['content'].strip()
                    record = scored('qwen-0.6b', split, row, answer, us,
                                    token_limit=response.get('stopped_limit', False))
                records.append(record)
                raw.write(json.dumps(record, ensure_ascii=False) + '\n')
                raw.flush()
                if index % 16 == 0:
                    print(split, index, flush=True)
    summary = summarize(records)
    print(json.dumps(summary), flush=True)
    print('receipt', save(args.output / 'results.json', dict(summary=summary, records=records)), flush=True)


if __name__ == '__main__':
    main()
