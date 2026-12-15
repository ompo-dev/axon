"""Fetch the pinned public Portuguese inputs without overwriting prior evidence."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT=Path('.axon-memory/m1-grounded-language-20261211')
AYA='https://huggingface.co/datasets/botbotrobotics/aya_dataset_pt/resolve/40343d896a9fc8e99b4890de40d5e097f8659774/'
PIRA='https://raw.githubusercontent.com/C4AI/Pira/4666d88f1ecec8c3662de3ffaa0d313d924529c2/Data/'
FILES=[('aya-train-00000-of-00001-port.parquet',AYA+'train-00000-of-00001-port.parquet',1736415,'5543ae30ff912c59ad1b231399d489993aa9bfd9b7c6a7b7d36eb9a7c0262265'),('aya-test-00000-of-00001-port.parquet',AYA+'test-00000-of-00001-port.parquet',57047,'da4a10de27667cb055a5e9ec95703d83628c7cd8a721578f84a9e609507d8a3b'),('pira-train.csv',PIRA+'train.csv',9037379,'36bc8fb17aab4d69a94dbf15d92f8e737a40462221ebff0af985f070039cf623'),('pira-validation.csv',PIRA+'validation.csv',980741,'f6cf524ce76572086a7a540810326a69d0fa633a236191eb309342893304ef24'),('pira-test.csv',PIRA+'test.csv',926707,'29013cdc302139e18f0610d549321b203b1cb01bf901e90f796a24bb58d78841')]

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,url,size,sha in FILES:
        path=ROOT/name
        if path.exists():data=path.read_bytes()
        else:
            with urlopen(url,timeout=60) as r:data=r.read(size+1)
            if len(data)!=size or hashlib.sha256(data).hexdigest()!=sha:raise ValueError('source differs: '+name)
            with path.open('xb') as f:f.write(data)
        if len(data)!=size or hashlib.sha256(data).hexdigest()!=sha:raise ValueError('local source differs: '+name)
        print(name,size,sha)

if __name__=='__main__':main()
