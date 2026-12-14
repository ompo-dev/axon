"""Freeze existing SLOG realization knowledge from train only."""
import importlib.util,json,hashlib
from pathlib import Path
s=importlib.util.spec_from_file_location('realize',Path(__file__).with_name('audit-m1-slog-realization.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
ROOT=a.ROOT
def acquire():
    lex,parser,pp,rc=a.e.acquire();_,data=a.e.a.acquire(a.e.b.read('train'));bank=a.z.acquire(data);return lex,parser,pp,rc,bank,a.inverse(pp,rc)
def main():
    out=ROOT/'realizer.axrl.json';assert not out.exists();_,_,_,_,bank,reverse=acquire();templates,morph,fallback,_=bank
    model=dict(version=1,templates=[[key,a.z.choose(c)] for key,c in sorted(templates.items())],morph=[[key,a.z.choose(c)] for key,c in sorted(morph.items())],fallback=[[key,a.z.choose(c)] for key,c in sorted(fallback.items())],reverse=[[key,pattern] for key,pattern in sorted(reverse.items())]);
    with out.open('x',encoding='utf8') as f:json.dump(model,f,separators=(',',':'))
    print(json.dumps(dict(bytes=out.stat().st_size,templates=len(templates),morph=len(morph),fallback=len(fallback),reverse=len(reverse),sha256=hashlib.sha256(out.read_bytes()).hexdigest())),flush=True)
if __name__=='__main__':main()
