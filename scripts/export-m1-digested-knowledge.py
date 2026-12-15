"""Export ONLY the accepted discrete relation graph; MLP groups stay in audit."""
import hashlib
import json
from pathlib import Path
import struct
ROOT=Path('.axon-memory/m1-weight-digestion-20261214')

def main():
    s=json.loads((ROOT/'digested.json').read_text(encoding='utf-8'))
    p=ROOT/'relations.axdg'
    with p.open('xb') as f:
        f.write(b'AXDG0001'+bytes.fromhex(s['source_sha'])+struct.pack('<H',len(s['words'])))
        for word,ids in zip(s['words'],s['neighbors']):
            b=word.encode();assert 0<len(b)<=160 and len(ids)==12
            f.write(bytes([len(b)])+b+struct.pack('<12H',*ids))
    print('payload',p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())

if __name__=='__main__':main()
