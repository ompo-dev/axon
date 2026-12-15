"""Acquire extractive structure on QuAC train and evaluate unseen development articles."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import random
import re
import subprocess
import time


spec = importlib.util.spec_from_file_location(
    'frontier', Path(__file__).with_name('audit-m1-reader-frontier.py'))
frontier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frontier)
coqa = frontier.coqa
TRAIN_SHA = 'ff5cca5a2e4b4d1cb5b5ced68b9fce88394ef6d93117426d6d4baafbcc05c56a'
SEED = 650581


def ordered(items, key):
    return sorted(items, key=lambda r: frontier.hashlib.sha256(
        f'{SEED}:{key(r)}'.encode()).digest())


def articles(data, excluded, contexts):
    grouped = {}
    for article in data['data']:
        title = frontier.normalize(article['title'])
        if title in excluded:
            continue
        for para in article['paragraphs']:
            text = para['context'].removesuffix('CANNOTANSWER').rstrip()
            if not text or frontier.normalize(text) in contexts:
                continue
            questions = para['qas']
            for i, q in enumerate(questions):
                refs = [r['text'] for r in q['answers']]
                assert refs
                impossible = refs.count('CANNOTANSWER') * 2 >= len(refs)
                refs = ['unknown'] if impossible else [a for a in refs if a != 'CANNOTANSWER']
                grouped.setdefault(title, []).append(dict(
                    story=title, turn=i + 1, domain='wikipedia', text=text, id=q['id'],
                    question=q['question'], history=' '.join(
                        v['question'] for v in questions[max(0, i - 2):i]),
                    impossible=impossible, answer=refs[0], references=refs))
    return grouped


def acquire(path, rows, mode):
    p = coqa.Process.__new__(coqa.Process)
    p.p = subprocess.Popen(
        [str(coqa.EXE), str(path.resolve()), mode], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf8', bufsize=1)
    counts = Counter()
    try:
        assert p.p.stdout.readline().strip() == 'READY'
        for epoch in range(3):
            order = rows.copy()
            random.Random(SEED + epoch).shuffle(order)
            for r in order:
                result = p.q('learn', question=r['question'], history=r['history'], text=r['text'],
                             answer=None if r['impossible'] else r['answer'])
                status = ('learned' if result.get('learned') else
                          'refused' if 'error' in result else 'unsupported')
                counts[status] += 1
            print(mode, epoch + 1, dict(counts), flush=True)
        assert p.q('save') == {'ok': True}
    finally:
        p.close()
    return counts


def infer(path, rows):
    p = coqa.Process(path)
    try:
        return coqa.infer(p, rows, True)
    finally:
        p.close()


def calibrate(rows, predictions):
    pairs = []
    n_no = sum(r['impossible'] for r in rows)
    n_yes = len(rows) - n_no
    assert n_no and n_yes
    for r, pred in zip(rows, predictions, strict=True):
        p = pred['proposal']
        if p:
            f1 = max(coqa.measure(p['text'], a)[1] for a in r['references'])
            pairs.append((p['margin'], r['impossible'], f1))
    pairs.sort(reverse=True)
    found = refused = 0
    candidates = [(0., max((v[0] for v in pairs), default=1))]
    for margin in sorted({v[0] for v in pairs}, reverse=True):
        while found < len(pairs) and pairs[found][0] == margin:
            found += 1
        answered = pairs[:found]
        refused = n_no - sum(impossible for _, impossible, _ in answered)
        f1 = sum(value for _, impossible, value in answered if not impossible) / n_yes
        candidates.append((f1 * refused / n_no, margin - 1))
    return max(candidates)[1]


def select(rows, n):
    chosen = []
    for impossible in (False, True):
        titles = Counter()
        before = len(chosen)
        for r in ordered(rows, lambda r: r['id']):
            if r['impossible'] == impossible and titles[r['story']] < 2:
                chosen.append(r)
                titles[r['story']] += 1
                if len(chosen) == before + n:
                    break
        assert len(chosen) == before + n
    return ordered(chosen, lambda r: r['id'] + '-order')


def record(mode, row, pred, margin):
    p = pred['proposal']
    answer = p['text'] if p and p['margin'] > margin else 'unknown'
    return frontier.scored(mode, 'quac', row, answer, pred['us'], proposal=p)


def sentence(row):
    question = set(coqa.norm(row['question']))
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', row['text']) if s.strip()]
    def relevance(s):
        words = coqa.norm(s)
        return len(question & set(words)) / max(1, len(words)) ** .5
    return max(sentences, key=relevance, default='unknown')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--dev', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--previous', required=True, type=Path)
    args = parser.parse_args()
    assert frontier.digest(args.train) == TRAIN_SHA and frontier.digest(args.dev) == frontier.SOURCE_SHA
    args.output.mkdir()
    previous = json.loads((args.previous / 'manifest.json').read_bytes())
    old_titles = {frontier.normalize(v['title']) for v in previous['external']}
    coqa_stories = coqa.load('train') + coqa.load('validation')
    already_seen = {frontier.normalize(r['story']) for r in coqa_stories}
    source = Path('.axon-memory/m1-grounded-language-20261211')
    prior_titles = set()
    for f in ('train.json', 'dev.json'):
        prior_titles.update(frontier.normalize(a.get('title', ''))
                            for a in json.loads((source / f).read_bytes())['data'])
    dev = articles(json.loads(args.dev.read_bytes()), prior_titles | old_titles, already_seen)
    dev_text = {frontier.normalize(r['text']) for v in dev.values() for r in v}
    train = articles(json.loads(args.train.read_bytes()), set(dev) | old_titles, dev_text)
    titles = ordered(train, str)
    fit = [row for title in titles[:1024] for row in train[title]]
    fit_text = {frontier.normalize(r['text']) for r in fit}
    cal = [row for title in titles[1024:1120] for row in train[title]
           if frontier.normalize(row['text']) not in fit_text]
    reserve = select([r for v in dev.values() for r in v], 64)
    control = select(reserve, 16)
    assert not ({r['story'] for r in fit} & {r['story'] for r in cal})
    assert not ({r['story'] for r in fit + cal} & {r['story'] for r in reserve})
    assert len({r['id'] for r in reserve}) == len(reserve)
    assert not ({r['id'] for r in reserve} & {v['id'] for v in previous['external']})
    assert not ({frontier.normalize(r['text']) for r in fit + cal} & dev_text)
    control_ids = {r['id'] for r in control}
    manifest = dict(seed=SEED, train=TRAIN_SHA, dev=frontier.SOURCE_SHA,
                    qwen=frontier.MODEL_SHA, qwen_settings=frontier.TEACHER_SETTINGS,
                    binary=frontier.digest(coqa.EXE), harness=frontier.digest(Path(__file__)),
                    previous=frontier.digest(args.previous / 'manifest.json'),
                    fit_titles=titles[:1024], calibration_titles=titles[1024:1120],
                    reserve=[dict(id=r['id'], title=r['story'],
                                  input_sha=frontier.hashlib.sha256(
                                      '\0'.join(r[k] for k in ('question', 'history', 'text')).encode()).hexdigest(),
                                  qwen=r['id'] in control_ids)
                             for r in reserve])
    print('split', len(fit), len(cal), len(reserve), flush=True)
    print('inputs', frontier.save(args.output / 'inputs.json', manifest), flush=True)
    checkpoints = {}
    results = []
    for mode, option in [('short', '--anchored'), ('extended', '--extended')]:
        path = args.output / (mode + '.axsr')
        fit_stats = acquire(path, fit, option)
        threshold = calibrate(cal, infer(path, cal))
        checkpoints[mode] = dict(hash=frontier.digest(path), threshold=threshold,
                                 bytes=path.stat().st_size, fit=dict(fit_stats))
    print('models', frontier.save(args.output / 'models.json', checkpoints), flush=True)
    for mode in checkpoints:
        path = args.output / (mode + '.axsr')
        before = infer(path, reserve[:4])
        predictions = infer(path, reserve)
        assert [p['proposal'] for p in before] == [p['proposal'] for p in predictions[:4]]
        for row, pred in zip(reserve, predictions, strict=True):
            results.append(record(mode, row, pred, checkpoints[mode]['threshold']))
    for row in reserve:
        results.append(frontier.scored('literal-sentence', 'quac', row, sentence(row), 0))
        results.append(frontier.scored('always-refuse', 'quac', row, 'unknown', 0))
    print('native', json.dumps(frontier.summarize(results)), flush=True)
    print('native receipt', frontier.save(args.output / 'native.json', results), flush=True)
    with frontier.teacher(args.output) as port, (args.output / 'qwen.jsonl').open('x', encoding='utf8') as raw:
        for n, row in enumerate(control, 1):
            start = time.perf_counter_ns()
            response = frontier.llm.request(
                port, 'completion', dict(frontier.TEACHER_SETTINGS, prompt=frontier.qwen_prompt(row)))
            score = frontier.scored('qwen-0.6b', 'quac', row, response['content'].strip(),
                                    (time.perf_counter_ns() - start) / 1000,
                                    token_limit=response.get('stopped_limit', False))
            results.append(score)
            raw.write(json.dumps(score, ensure_ascii=False) + '\n')
            raw.flush()
            if n % 8 == 0:
                print('qwen', n, flush=True)
    paired = frontier.summarize([r for r in results if r['id'] in control_ids])
    print('paired', json.dumps(paired), flush=True)
    print('receipt', frontier.save(args.output / 'results.json',
          dict(native=frontier.summarize([r for r in results if r['mode'] != 'qwen-0.6b']),
               paired=paired, records=results)), flush=True)


if __name__ == '__main__':
    main()
