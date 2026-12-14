"""Pinned official Qwen checkpoint and llama.cpp CPU executable, local only."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
import zipfile

ROOT=Path('.axon-memory/m1-llm-control-20261214')
FILES=[('llama-b6500-bin-win-cpu-x64.zip','https://github.com/ggml-org/llama.cpp/releases/download/b6500/llama-b6500-bin-win-cpu-x64.zip',13992302,'73e00267e852e666a6fce2c3fb7a2603dd1934a37259f3f45c2c1b6983fa605a'),('Qwen3-0.6B-Q8_0.gguf','https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf',639446688,'9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031')]

def main():
    ROOT.mkdir(exist_ok=True)
    for name,url,size,sha in FILES:
        p=ROOT/name
        if not p.exists():
            tmp=p.with_suffix(p.suffix+'.part');h=hashlib.sha256();n=0;mark=0
            with urlopen(url,timeout=90) as r,tmp.open('xb') as f:
                while data:=r.read(1024*1024):
                    n+=len(data);assert n<=size;h.update(data);f.write(data)
                    if n//50000000>mark:mark=n//50000000;print(name,n,size,flush=True)
            assert n==size and h.hexdigest()==sha;tmp.rename(p)
        with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha and p.stat().st_size==size
        print('verified',name,size,sha,flush=True)
        if name.endswith('.zip'):
            dst=ROOT/'llama';dst.mkdir(exist_ok=True)
            with zipfile.ZipFile(p) as z:
                for v in z.infolist():
                    dest=(dst/v.filename).resolve();assert dest.is_relative_to(dst.resolve())
                z.extractall(dst)

if __name__=='__main__':main()
