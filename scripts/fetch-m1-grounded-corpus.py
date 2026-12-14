"""Fetch immutable public QA inputs, verify SHA-256, never overwrite."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT=Path('.axon-memory/m1-grounded-language-20261211')
SQUAD='https://raw.githubusercontent.com/nunorc/squad-v1.1-pt/da73fd9d7ae32ab063882c02e4be3bfda4a12193/'
FILES=(('train.json',SQUAD+'train-v1.1-pt.json',34143290,'3ffd847d1a210836f5d3c5b6ee3d93dbc873eece463738820158dc721b67ed2f'),
       ('dev.json',SQUAD+'dev-v1.1-pt.json',5389305,'cc27ce3bba8b06056bdd1c042944beb9cc926f21f53b47f21760989be9aa90cf'),
       ('lari.csv','https://huggingface.co/datasets/jjuliar/plndataset/resolve/50c0ca0bbd3abf984f47394661e4fc8d56f223d6/dados_formatados.csv',446621,'9a3a5b1ae2ccf3b96ed88f72c0536e568047b849aae43f2454fdfd6e28947bd5'))

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,url,size,digest in FILES:
        path=ROOT/name
        if path.exists():
            if path.stat().st_size!=size or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'existing source differs: {name}')
        else:
            with urlopen(url,timeout=60) as response:data=response.read(size+1)
            if len(data)!=size or hashlib.sha256(data).hexdigest()!=digest:raise ValueError(f'source differs: {name}')
            with path.open('xb') as f:f.write(data)
        print(name,size,digest)

if __name__=='__main__':main()
