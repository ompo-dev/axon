"""Matched AmbiEnt comparison on curated pairs with their disambiguations."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import runpy
import socket
import subprocess
import time

def read(path):
    return json.loads(path.read_bytes())

def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    module = runpy.run_path(str(Path(__file__).with_name('audit-m1-local-llm.py')))
    root = module['ROOT']
    exe = next((root/'llama').rglob('llama-server.exe'))
    model = root/'Qwen3-0.6B-Q8_0.gguf'
    with model.open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
    if digest != '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031':
        raise ValueError('model')
    records = read(args.campaign/'outcomes.json')
    originals = {r['id']:r for r in records if r['family']=='curated' and r['origin']=='original'}
    readings = {}
    for r in records:
        if r['family']=='curated' and r['origin']=='reading':
            readings.setdefault(r['id'].split('.')[0],[]).append(r)
    rng = random.Random(928416)
    pairs = [[originals[k],rng.choice(readings[k])]
             for k in rng.sample(sorted(originals.keys() & readings.keys()),32)]
    rows = [r for pair in pairs for r in pair]
    args.out.mkdir()
    inputs = [{k:r[k] for k in ('id','premise','hypothesis')} for r in rows]
    save(args.out/'inputs.json',inputs)
    threshold = read(args.campaign/'calibration.json')['thresholds']['ordered']
    save(args.out/'freeze.json',dict(model=digest, threshold=threshold, ids=[r['id'] for r in inputs],
          runner=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    q = module['request']
    with (args.out/'server.log').open('x',encoding='utf8') as log:
        p = subprocess.Popen([str(exe),'-m',str(model),'--host','127.0.0.1','--port',str(port),
                              '-ngl','0','-t','4','-tb','4','-c','4096','-np','1'],
                             stdout=log,stderr=log)
        predictions = []
        try:
            for _ in range(240):
                if p.poll() is not None:
                    raise RuntimeError('inspect server.log')
                try:
                    if q(port,'health').get('status')=='ok':
                        break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError('health timeout')
            with (args.out/'responses.jsonl').open('x',encoding='utf8') as stream:
                for r in inputs:
                    prompt = ('<|im_start|>system\nGiven a premise and a hypothesis, reply '
                              'YES if distinct plausible meanings change whether the hypothesis '
                              'is entailed, contradicted or neutral. Reply NO if the relationship '
                              'has only one plausible interpretation. A neutral relationship '
                              'can be unambiguous. Output exactly YES or NO.<|im_end|>\n'
                              f'<|im_start|>user\nPremise: {r["premise"]}\nHypothesis: {r["hypothesis"]}'
                              '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
                    result=q(port,'completion',dict(prompt=prompt, temperature=0,n_predict=5,
                        cache_prompt=True,grammar='root ::= "YES" | "NO"',stop=['<|im_end|>']))
                    answer=result['content'].strip()
                    predictions.append(answer)
                    stream.write(json.dumps(dict(id=r['id'],answer=answer))+'\n')
                    stream.flush()
        finally:
            p.terminate()
            p.wait(timeout=20)
    results=[]
    for r, got in zip(rows,predictions,strict=True):
        results.append(dict(id=r['id'], expected='YES' if r['ambiguity'] else 'NO',
            axon='YES' if r['ordered']>=threshold else 'NO',qwen=got))
    save(args.out/'scored.json',results)
    summary={k:dict(exact=sum(r[k]==r['expected'] for r in results),
                    pairs=sum(all(r[k]==r['expected'] for r in results[i:i+2])
                              for i in range(0,len(results),2)))
             for k in ['axon','qwen']}
    save(args.out/'report.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
