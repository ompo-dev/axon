"""Stronger Qwen controls on the frozen SLOG recipient pilot cases."""

import argparse
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import socket
import subprocess
import time


spec = importlib.util.spec_from_file_location('frontier', Path(__file__).with_name('audit-m1-semantic-frontier.py'))
frontier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frontier)

DEMOS = (
    ('Rosa [handed] Lee a book.', 'book, Lee, Rosa, pen', 'Lee'),
    ('Maya greeted the nurse that Joe [sent] a letter to.', 'Maya, letter, Joe, nurse', 'nurse'),
)
MODES = {
    'word': dict(n_predict=12, temperature=0),
    'thinking': dict(n_predict=256, temperature=.6, top_p=.95, top_k=20, min_p=0),
}


def prompt(case, thinking):
    words = case['text'].split()
    values = [words[i] for i in case['choices']]
    words[case['predicate']] = '[' + words[case['predicate']] + ']'
    system = ('<|im_start|>system\nFind the recipient of the verb in brackets. '
              'The recipient is who gets the item, including a recipient mentioned earlier in the sentence. '
              'Return one word from the given choices.<|im_end|>\n')
    dialogue = ''.join(
        f'<|im_start|>user\n{example}\nChoices: {options}\nWho gets the item?<|im_end|>\n'
        f'<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}<|im_end|>\n'
        for example, options, answer in DEMOS
    )
    task = ('<|im_start|>user\n' + ' '.join(words) + '\nChoices: ' + ', '.join(values)
            + '\nWho gets the item? Answer with the exact choice word.'
            + '<|im_end|>\n<|im_start|>assistant\n<think>\n')
    return system + dialogue + task + ('' if thinking else '\n</think>\n\n'), values


def answer_index(completion, choices, thinking):
    text = completion['content'].strip()
    if thinking and '</think>' not in text:
        # Some llama.cpp builds omit the delimiter from decoded text. Credit
        # only an explicit answer at the end, never an option inside the trace.
        answer = re.search(r'''\banswer\s*(?:is|should be|:)\s*["'`*]*
                            (?:(?:the|a|an)\s+)?([\w-]+)[.!"'`*\s]*\Z''', text, flags=re.I | re.X)
    else:
        text = text.rsplit('</think>', 1)[-1].strip()
        answer = re.fullmatch(r'(?:answer:\s*)?(?:(?:the|a|an)\s+)?([\w-]+)[.!]?', text, flags=re.I)
    if answer is None:
        return None
    value = answer.group(1).casefold()
    return next(('ABCD'[i] for i, word in enumerate(choices) if word.casefold() == value), None)


def rescore(cases, source, output):
    counts = defaultdict(Counter)
    records = []
    for line in source.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['mode'] != 'thinking':
            continue
        case = cases[row['case']]
        words = case['text'].split()
        answer = answer_index(dict(content=row['completion']), [words[i] for i in case['choices']], True)
        counts[case['family']].update(n=1, answered=answer is not None, correct=answer == case['correct'])
        records.append(dict(case=row['case'], answer=answer, correct=case['correct']))
    output.mkdir()
    data = dict(input=frontier.digest(source), scorer=frontier.digest(Path(__file__)),
                totals=sum(counts.values(), Counter()), families=counts, records=records)
    frontier.write_json(output / 'rescored.json', data)
    print(json.dumps(data['totals']), flush=True)


def compare(port, cases, indices, results):
    for mode, settings in MODES.items():
        counts = defaultdict(Counter)
        times = []
        thinking = mode == 'thinking'
        for completed, i in enumerate(indices[mode], 1):
            case = cases[i]
            text, choices = prompt(case, thinking)
            body = dict(settings, prompt=text, seed=frontier.SEED + i, cache_prompt=True)
            if not thinking:
                choices_grammar = ' | '.join(json.dumps(s) for word in choices for s in (word, ' ' + word))
                body['grammar'] = 'root ::= ' + choices_grammar
            start = time.perf_counter_ns()
            completion = frontier.llm.request(port, 'completion', body)
            times.append((time.perf_counter_ns() - start) / 1000)
            answer = answer_index(completion, choices, thinking)
            counts[case['family']].update(n=1, answered=answer is not None, correct=answer == case['correct'],
                                         token_limits=completion.get('stopped_limit', False) or completion.get('stop_type') == 'limit')
            row = dict(mode=mode, case=i, answer=answer, correct=case['correct'], us=times[-1],
                       completion=completion['content'])
            results.write(json.dumps(row) + '\n')
            results.flush()
            if completed % 12 == 0:
                print(f'{mode} {completed}/{len(indices[mode])}', flush=True)
        yield mode, dict(totals=sum(counts.values(), Counter()), families=counts, **frontier.metrics_us(times))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--rescore', type=Path, help='replay a saved JSONL receipt without inference')
    args = cli.parse_args()
    previous = json.loads(args.manifest.read_bytes())
    cases = previous['qwen']['cases']
    if args.rescore:
        rescore(cases, args.rescore, args.output)
        return
    strata = defaultdict(list)
    for i, case in enumerate(cases):
        strata[case['family'], case['correct']].append(i)
    indices = dict(word=list(range(len(cases))), thinking=sorted(i for group in strata.values() for i in group[:2]))
    model = frontier.llm.ROOT / 'Qwen3-0.6B-Q8_0.gguf'
    server = next((frontier.llm.ROOT / 'llama').rglob('llama-server.exe'))
    model_sha = frontier.pin(model, previous['qwen']['model'])
    server_sha = frontier.pin(server, previous['qwen']['executable'])
    args.output.mkdir()
    frontier.write_json(args.output / 'manifest.json', dict(cases=frontier.digest(args.manifest),
                        probe=frontier.digest(Path(__file__)), model=model_sha, server=server_sha,
                        modes=MODES, indices=indices, demos=DEMOS, threads=4, context=2048))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [str(server.resolve()), '-m', str(model.resolve()), '--host', '127.0.0.1',
               '--port', str(port), '-ngl', '0', '-t', '4', '-tb', '4', '-c', '2048', '-np', '1']
    with (args.output / 'qwen.log').open('xb') as log, (args.output / 'records.jsonl').open('x', encoding='utf-8') as results:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError('Qwen failed to start')
                try:
                    if frontier.llm.request(port, 'health').get('status') == 'ok':
                        break
                except OSError:
                    pass
                time.sleep(.25)
            else:
                raise TimeoutError('Qwen server startup')
            summary = {}
            for mode, metrics in compare(port, cases, indices, results):
                summary[mode] = metrics
                print(json.dumps(dict(mode=mode, **metrics)), flush=True)
            frontier.write_json(args.output / 'summary.json', summary)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)


if __name__ == '__main__':
    main()
