"""Local interactive AXON lab. Default is selective, sourced recall.

Free generation is explicitly experimental, opt-in, and never presented as fact.
Use a private single-writer JSON bank. No internet or pretrained LLM at inference.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from axon_associative_runtime import Memory

ROOT=Path('.axon-memory/m1-grounded-language-20261211')

def main():
    p=argparse.ArgumentParser();p.add_argument('--bank',required=True);p.add_argument('--model',default=str(ROOT/'associative-language-20261214/compact-selective.npz'));p.add_argument('--experimental-generate',action='store_true');p.add_argument('--jsonl',action='store_true');args=p.parse_args()
    memory=Memory(args.model,args.bank);generator=None
    if args.experimental_generate:
        spec=importlib.util.spec_from_file_location('interactive',Path(__file__).with_name('audit-m1-interactive-language.py'));i=importlib.util.module_from_spec(spec);spec.loader.exec_module(i)
        i.torch.set_num_threads(1);t=i.u.Tokenizer.from_file(str(ROOT/'utterances-v1/tokenizer.json'));generator=i.u.Generator(t.get_vocab_size());generator.birth();generator.load_state_dict(i.torch.load(ROOT/'interactive-language-20261214/dialogue.pt',weights_only=True,map_location='cpu'));generator.eval()
    if not args.jsonl:print('AXON laboratorio | /remember {"question":...,"answer":...,"source":...} | /forget ID | /exit',flush=True)
    for line in sys.stdin:
        q=line.strip()
        if q=='/exit':break
        try:
            if len(q.encode())>24000:raise ValueError('input budget')
            if q.startswith('/remember '):memory.remember(json.loads(q[10:]));r={'status':'remembered'}
            elif q.startswith('/forget '):memory.forget(q[8:].strip());r={'status':'forgotten'}
            else:
                r=memory.ask(q)
                if r['status']=='abstain' and generator is not None:r={'status':'unverified-generation','answer':i.generate(generator,t,i.source(t,q),64)[0]}
            if args.jsonl:print(json.dumps(r,ensure_ascii=True),flush=True)
            elif r['status']=='recalled':print(r['answer']+' [memoria: '+r['source']+']',flush=True)
            elif r['status']=='unverified-generation':print('[geracao experimental nao verificada] '+r['answer'],flush=True)
            elif r['status']=='abstain':print('Ainda nao tenho conhecimento suficiente para responder com seguranca.',flush=True)
            elif r['status']=='conflict':print('Encontrei registros conflitantes. Preciso de confirmacao da fonte.',flush=True)
            else:print(r['status'],flush=True)
        except (ValueError,KeyError,OSError,TypeError) as error:print(json.dumps({'status':'error','detail':str(error)},ensure_ascii=True),flush=True)

if __name__=='__main__':main()
