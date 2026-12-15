"""Train sparse intent and BIO classifiers and evaluate public MASSIVE partitions.

The runtime observes text only. Reserve predictions are generated once from a
fixed configuration. Scores on previously consumed partitions are diagnostic.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC
from scipy.sparse import hstack

CONTRACT = {
    'pt-PT': 'af89ce740b98e8fe73a0fb3ba69a296837910f037e954b87409ef41d467d3da0',
    'es-ES': '310462a79fa181ff83c643a8d356c7b8155fd37a25e80a77ba3ca9b29305c4a5',
}
SLOT = re.compile(r'\[([a-z_]+)\s*:\s*([^\[\]]+)\]')
ALPHA = 0.00003


def canonical(text):
    return ' '.join(text.lower().split()).rstrip('.?!').rstrip()


def save(directory, name, value):
    with (directory / (name + '.json')).open('x', encoding='utf-8') as output:
        json.dump(value, output, ensure_ascii=False, allow_nan=False)


def annotation(row):
    segments = []
    offset = 0
    for match in SLOT.finditer(row['annot_utt']):
        segments.append((None, row['annot_utt'][offset:match.start()]))
        segments.append((match[1], match[2].strip()))
        offset = match.end()
    segments.append((None, row['annot_utt'][offset:]))
    words, tags = [], []
    for role, segment in segments:
        tokens = segment.lower().split()
        words.extend(tokens)
        tags.extend(('B:' if i == 0 else 'I:') + role if role else 'O'
                    for i in range(len(tokens)))
    if not words:
        raise ValueError(row['id'])
    words[-1] = words[-1].rstrip('.?!')
    if not words[-1]:
        words.pop()
        tags.pop()
    if ' '.join(words) != canonical(row['utt']):
        raise ValueError('within-token annotation at ' + row['id'])
    return row['intent'], tags


def extract(words, tags):
    pairs = []
    for word, tag in zip(words, tags, strict=True):
        if tag.startswith('B:'):
            pairs.append([tag[2:], word])
        elif tag.startswith('I:'):
            pairs[-1][1] += ' ' + word
    return pairs


def features(words, i, intent, lexicon, masked=None):
    word = words[i]
    item = {'intent=' + intent: 1}
    for delta in (-3, -2, -1, 0, 1, 2, 3):
        index = i + delta
        token = words[index] if 0 <= index < len(words) else '<s>' if index < 0 else '</s>'
        if masked is not None and index in masked:
            continue
        shape = re.sub('[0-9]+', '0', token)
        item[f'{delta}:word={token}'] = 1
        if abs(delta) <= 1:
            for length in (2, 3, 4):
                item[f'{delta}:end={token[-length:]}'] = 1
                item[f'{delta}:begin={token[:length]}'] = 1
            for key in lexicon.get(token, ()):
                item[f'{delta}:role={key}'] = 1
        if shape != token:
            item[f'{delta}:number={shape}'] = 1
        if abs(delta) <= 2:
            item[f'{intent}:{delta}={token}'] = 1
    for delta in (-2, -1, 0, 1):
        k = i + delta
        if 0 <= k < len(words) - 1 and (masked is None or not ({k, k+1} & masked)):
            item[f'{delta}:bigram=' + ' '.join(words[k:k+2])] = 1
    item[f'offset-start={min(i, 5)}'] = 1
    item[f'offset-end={min(len(words) - i - 1, 5)}'] = 1
    if len(word) >= 3 and (masked is None or i not in masked):
        for k in range(len(word)-2):
            item['trigram=' + word[k:k+3]] = 1
    return item


def token_rows(examples, lexicon, delexicalize):
    for tokens, intent, labels in examples:
        for i in range(len(tokens)):
            yield features(tokens, i, intent, lexicon), labels[i]
        if delexicalize:
            masked = {i for i, tag in enumerate(labels) if tag != 'O'}
            if masked:
                for i in range(len(tokens)):
                    yield features(tokens, i, intent, lexicon, masked), labels[i]


def viterbi(emission, trans, first_allowed):
    score = emission[0] + first_allowed
    back = []
    for row in emission[1:]:
        table = score[:, None] + trans
        predecessor = np.argmax(table, axis=0)
        score = table[predecessor, np.arange(len(row))] + row
        back.append(predecessor)
    index = int(score.argmax())
    best = float(score[index])
    path = [index]
    for predecessor in reversed(back):
        index = predecessor[index]
        path.append(index)
    return best, path[::-1]


def score(ref, got, training):
    by_family = defaultdict(Counter)
    by_novelty = defaultdict(Counter)
    exact = intent = coverage = 0
    for r, p in zip(ref, got, strict=True):
        assert r['id'] == p['id']
        expected = r['structure']
        hit = expected == p['structure']
        exact += hit
        intent += r['intent'] == p['intent']
        coverage += p['structure'] is not None
        by_family[r['intent']].update(cases=1, exact=int(hit))
        pairs = expected[1]
        family = r['intent']
        for name, condition in (
            ('value-unseen', any(tuple(pair) not in training['values'] for pair in pairs)),
            ('multiword', any(' ' in value for _, value in pairs)),
            ('roles-unseen', (family, tuple(role for role, _ in pairs)) not in training['roles']),
        ):
            if condition:
                by_novelty[name].update(cases=1, exact=int(hit))
    return dict(total=len(ref), exact=exact, intent=intent, coverage=coverage,
                min_family=min(v['exact']/v['cases'] for v in by_family.values()),
                family=by_family, novelty=by_novelty)


def run(args):
    raw = args.source.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != CONTRACT[args.source.stem]:
        raise ValueError('unexpected release')
    rows = [json.loads(line) for line in raw.splitlines()]
    reserved = {r['worker_id'] for r in rows
                if int(sha256(r['worker_id'].encode()).hexdigest()[:8], 16) % 5 == 0}
    pool = [r for r in rows if r['partition'] == 'train' and r['worker_id'] not in reserved]
    if args.reserve:
        groups = {
            'worker': [r for r in rows if r['worker_id'] in reserved],
            'original-test': [r for r in rows if r['partition'] == 'test' and r['worker_id'] not in reserved],
        }
    else:
        groups = {'development': [r for r in rows if r['partition'] == 'dev' and r['worker_id'] not in reserved]}
    train_text = {canonical(r['utt']) for r in pool}
    excluded = {key: sum(canonical(r['utt']) in train_text for r in group) for key, group in groups.items()}
    groups = {key: [r for r in group if canonical(r['utt']) not in train_text] for key, group in groups.items()}
    freeze = dict(corpus=digest, learner=sha256(Path(__file__).read_bytes()).hexdigest(),
                  train=[r['id'] for r in pool], workers=sorted(reserved),
                  groups={key: [r['id'] for r in group] for key, group in groups.items()},
                  exact_overlap_excluded=excluded,
                  joint_weights=[.25] if args.reserve else [0, .1, .25, .5],
                  seed=982063, slot_alpha=ALPHA, delexicalize=args.delexicalize)
    args.output.mkdir()
    save(args.output, 'freeze', freeze)

    start = time.perf_counter()
    examples = [(canonical(r['utt']).split(), *annotation(r)) for r in pool]
    intents = [intent for _, intent, _ in examples]
    char = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    word = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), token_pattern=r'[^\s]+', sublinear_tf=True)
    texts = [' '.join(words) for words, _, _ in examples]
    train_matrix = hstack((char.fit_transform(texts), word.fit_transform(texts)), format='csr')
    literal_index = train_matrix.T.tocsr()
    clf = LinearSVC(C=3, random_state=982063).fit(train_matrix, intents)
    counts, roles, lexicon = defaultdict(Counter), defaultdict(set), defaultdict(Counter)
    seen_values, seen_roles = set(), set()
    for tokens, intent, tags in examples:
        roles[intent].update(tags)
        counts[intent].update(zip(['<s>'] + tags, tags))
        pairs = extract(tokens, tags)
        seen_values.update(map(tuple, pairs))
        seen_roles.add((intent, tuple(role for role, _ in pairs)))
        for token, tag in zip(tokens, tags, strict=True):
            lexicon[token][tag] += 1
    stable_lexicon = {token: [tag for tag, n in bucket.items() if n >= 2]
                      for token, bucket in lexicon.items()}
    training = dict(values=seen_values, roles=seen_roles)
    encoder = DictVectorizer(dtype=np.float32)
    tags = []
    def feature_stream():
        for row, label in token_rows(examples, stable_lexicon, args.delexicalize):
            tags.append(label)
            yield row
    matrix = encoder.fit_transform(feature_stream())
    tagger = SGDClassifier(loss='log_loss', alpha=ALPHA, max_iter=65, tol=0.0002,
                           random_state=982063, n_jobs=3).fit(matrix, tags)
    del matrix
    transitions = {}
    classes = tagger.classes_
    for intent, domain in roles.items():
        masked = np.array([0 if label in domain else -np.inf for label in classes])
        first = np.array([0 if not label.startswith('I:') else -np.inf for label in classes]) + masked
        transition = np.array([
            [np.log1p(counts[intent][prev, label]) if not label.startswith('I:')
             or prev in ('B:' + label[2:], label) else -np.inf
             for label in classes] for prev in classes])
        # Normalize per predecessor. Otherwise high-frequency tags gain a
        # spurious reward at every position as the path gets longer.
        norm = np.log(np.exp(transition).sum(axis=1, keepdims=True))
        transitions[intent] = first, .14 * (transition - norm) + masked
    print(json.dumps(dict(train=len(pool), training_s=time.perf_counter()-start,
                          intent_features=train_matrix.shape[1], slot_features=len(encoder.vocabulary_))), flush=True)
    for name, group in groups.items():
        payload = [dict(id=r['id'], text=r['utt']) for r in group]
        save(args.output, f'{name}-inputs', payload)
        prediction = {str(weight): [] for weight in freeze['joint_weights']}
        literal = []
        canonical_text = [canonical(r['text']) for r in payload]
        x = hstack((char.transform(canonical_text), word.transform(canonical_text)), format='csr')
        scores = clf.decision_function(x)
        neighbors = np.concatenate([
            np.asarray((x[start:start+32] @ literal_index).argmax(axis=1)).ravel()
            for start in range(0, len(payload), 32)
        ])
        # Score tags in batches. This also avoids reformatting a transposed
        # sparse matrix once for every intent candidate.
        jobs = []
        for i, line in enumerate(canonical_text):
            words = line.split()
            for j in np.argsort(scores[i], kind='stable')[-3:][::-1]:
                if words:
                    jobs.append((i, j, words, str(clf.classes_[j])))
        paths = defaultdict(list)
        coefficients = tagger.coef_.T.copy()
        for start in range(0, len(jobs), 48):
            chunk = jobs[start:start+48]
            matrix = encoder.transform(features(words, k, intent, stable_lexicon)
                                       for _, _, words, intent in chunk for k in range(len(words)))
            emissions = matrix @ coefficients + tagger.intercept_
            emissions -= np.logaddexp.reduce(emissions, axis=1, keepdims=True)
            offset = 0
            for i, j, words, intent in chunk:
                emission = emissions[offset:offset+len(words)]
                offset += len(words)
                first, trans = transitions[intent]
                best, path = viterbi(emission, trans, first)
                paths[i].append((float(scores[i, j]), best/len(words), intent,
                                 extract(words, classes[path])))
        for i, request in enumerate(payload):
            if not paths[i]:
                for output in prediction.values():
                    output.append(dict(id=request['id'], intent=None, structure=None))
            else:
                for weight in freeze['joint_weights']:
                    _, _, intent, slots = max(paths[i], key=lambda r: r[0] + weight*r[1])
                    prediction[str(weight)].append(dict(id=request['id'], intent=intent, structure=[intent, slots]))
            neighbor = neighbors[i]
            tokens, intent, labels = examples[neighbor]
            literal.append(dict(id=request['id'], intent=intent, structure=[intent, extract(tokens, labels)]))
        # References are decoded only after inference.
        expected = []
        for row in group:
            try:
                intent, labels = annotation(row)
                structure = [intent, extract(canonical(row['utt']).split(), labels)]
            except ValueError:
                structure = [row['intent'], [[m[1], canonical(m[2])] for m in SLOT.finditer(row['annot_utt'])]]
            expected.append(dict(id=row['id'], intent=row['intent'], structure=structure))
        save(args.output, f'{name}-expected', expected)
        save(args.output, f'{name}-predictions', dict(candidates=prediction, literal=literal))
        results = {key: score(expected, rows, training) for key, rows in prediction.items()}
        results['literal'] = score(expected, literal, training)
        save(args.output, f'{name}-scores', results)
        print(json.dumps(dict(group=name, **{k: {x: val[x] for x in ('total','exact','intent','min_family')}
                                            for k, val in results.items()})), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reserve', action='store_true')
    parser.add_argument('--delexicalize', action='store_true')
    run(parser.parse_args())
