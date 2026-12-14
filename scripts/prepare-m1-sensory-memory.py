"""Export verified Pira observations to a bounded native fixture, no tokenizer."""
import csv
import hashlib
import struct
from pathlib import Path

ROOT=Path('.axon-memory/m1-grounded-language-20261211')
SOURCES={'train':'36bc8fb17aab4d69a94dbf15d92f8e737a40462221ebff0af985f070039cf623','validation':'f6cf524ce76572086a7a540810326a69d0fa633a236191eb309342893304ef24','test':'29013cdc302139e18f0610d549321b203b1cb01bf901e90f796a24bb58d78841'}

def main():
    path=ROOT/'sensory-memory-v1.bin'
    with path.open('xb') as f:
        f.write(b'AXSM0001')
        for name,sha in SOURCES.items():
            p=ROOT/f'pira-{name}.csv';assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
            with p.open(encoding='utf-8-sig',newline='') as r:rows=[x for x in csv.DictReader(r) if all(x[k].strip() for k in ('question_pt_origin','question_pt_paraphase','answer_pt_origin'))]
            f.write(struct.pack('<I',len(rows)))
            for x in rows:
                for k in ('question_pt_origin','question_pt_paraphase','answer_pt_origin'):
                    b=x[k].encode();assert 0<len(b)<=16384;f.write(struct.pack('<I',len(b)));f.write(b)
            print(name,len(rows))
    print('fixture',path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':main()
