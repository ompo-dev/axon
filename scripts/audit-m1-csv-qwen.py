"""Compare the public development CSV pipeline with local Qwen3-0.6B."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import runpy
import socket
import statistics
import subprocess
import time

MODEL_SHA = '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'
MODEL_DIR = Path('.axon-memory/m1-llm-control-20261214')
LIMIT = 16

def save(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False)

def read(path):
    return json.loads(path.read_bytes())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--plain', action='store_true')
    args = parser.parse_args()
    exe = next((MODEL_DIR/'llama').rglob('llama-server.exe'))
    model = MODEL_DIR/'Qwen3-0.6B-Q8_0.gguf'
    with model.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != MODEL_SHA:
            raise ValueError('unexpected model')
    case_indices = random.Random(822384).sample(range(64), LIMIT)
    cases = read(args.campaign/'cases.json')
    requests, reference = [], []
    for i in case_indices:
        case = cases[i]
        payload = read(args.campaign/case['input'])
        history = payload['turns']
        context = history[2]['text']
        csv = (args.campaign/case['csv']).read_text(encoding='utf-8')
        answers = read(args.campaign/case['answer'])
        native = read(args.campaign/f'integrated-{i}-predictions.json')
        for turn in (1, 3, 4, 7, 11):
            facts = '' if turn in (1, 7) else context
            if turn == 11:
                facts += '\nOutra fonte afirma: ' + history[10]['text']
            request = history[turn]['text']
            if args.plain:
                who = context.removeprefix('defina saldo de ').split(' como ', 1)[0]
                balance = f'o saldo pessoal de {who} no contexto'
                winner = 'o total líquido do cliente com maior total líquido no CSV'
                question = {1: f'Calcule {winner}.',
                            3: f'Some {balance} ao valor de {winner}.',
                            4: f'Subtraia {balance} do valor de {winner}.',
                            7: f'Some 2 quilos ao valor em reais de {winner}.',
                            11: f'Some {balance} ao valor de {winner}.'}[turn]
            else:
                question = request
            system = (
                'Interprete apenas os dados e fatos fornecidos. Em cada linha, multiplique '
                'quantidade (ou unidades) por preço (ou valor-unitario). Quantidades negativas '
                'são devoluções. Some por cliente (ou comprador). A expressão '
                '"medida aplique result-value em destaque agrupe dados em dados" significa '
                'o valor líquido do cliente com maior total. Se houver evidências contraditórias '
                'para um saldo solicitado, use "conflict". Se reais forem somados a quilos, use '
                '"unit-mismatch". Responda somente um número inteiro para um valor em reais, '
                'ou uma dessas duas expressões quando aplicável.'
            )
            prompt = (f'<|im_start|>system\n{system}<|im_end|>\n'
                      f'<|im_start|>user\nCSV:\n{csv}\nContexto:\n{facts}\nPedido:\n{question}'
                      '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
            cid = f'{i}-{turn}'
            ans = answers[turn]
            expected = str(ans['value']['value']) if ans['status']=='answer' else ans['status']
            actual = native[turn]['actual']
            prior = str(actual['value']['value']) if actual['status']=='answer' else actual['status']
            requests.append(dict(id=cid, turn=turn, prompt=prompt))
            reference.append(dict(id=cid, expected=expected, axon=prior))
    args.out.mkdir()
    save(args.out/'inputs.json', requests)
    save(args.out/'references.json', reference)
    save(args.out/'freeze.json', {
        name: hashlib.sha256((args.out/name).read_bytes()).hexdigest()
        for name in ['inputs.json','references.json']})
    request = runpy.run_path(str(Path(__file__).with_name('audit-m1-local-llm.py')))['request']
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0))
        port = listener.getsockname()[1]
    with (args.out/'server.log').open('x', encoding='utf-8') as log:
        proc = subprocess.Popen([str(exe),'-m',str(model),'--host','127.0.0.1','--port',str(port),
                                 '-ngl','0','-t','4','-tb','4','-c','4096','-np','1'],
                                stdout=log, stderr=log)
        predictions = []
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError('inspect server.log')
                try:
                    if request(port,'health').get('status') == 'ok':
                        break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError('server timeout')
            with (args.out/'responses.jsonl').open('x', encoding='utf-8') as stream:
                for row in requests:
                    start = time.perf_counter()
                    result = request(port,'completion',dict(prompt=row['prompt'], temperature=0,
                        n_predict=18, cache_prompt=True, stop=['<|im_end|>'],
                        grammar='root ::= ("-"? [0-9]+ | "conflict" | "unit-mismatch")'))
                    ms = 1000*(time.perf_counter()-start)
                    pred = dict(id=row['id'], answer=result['content'].strip(), latency_ms=ms,
                                turn=row['turn'], timings=result.get('timings'))
                    predictions.append(pred)
                    stream.write(json.dumps(pred)+'\n')
                    stream.flush()
        finally:
            proc.terminate()
            proc.wait(timeout=20)
    pairs = list(zip(reference, predictions, strict=True))
    report = {}
    for name, subset in [('all', pairs)] + [(str(t), [(a,b) for a,b in pairs if b['turn']==t]) for t in (1,3,4,7,11)]:
        report[name] = dict(n=len(subset), axon=sum(a['axon']==a['expected'] for a,b in subset),
                            qwen=sum(b['answer']==a['expected'] for a,b in subset),
                            qwen_median_ms=statistics.median(b['latency_ms'] for a,b in subset))
    save(args.out/'metrics.json', report)
    print(json.dumps(report), flush=True)

if __name__ == '__main__':
    main()
