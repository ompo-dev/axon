"""Export contracted graph bank from the frozen train-derived artifacts."""
import json,hashlib
from pathlib import Path
ROOT=Path('.axon-memory/m1-cogs-v1')
def main():
    source=ROOT/'graphs.axcg.json';assert hashlib.sha256(source.read_bytes()).hexdigest()=='ec20563a782a01f025711dfe50510d174a22634cb784657dbc225262c84dd3b4'
    report=json.loads((ROOT/'reduction-v2.json').read_bytes());assert report['chosen']=='reduce'
    bank=json.loads(source.read_bytes());bank['version']=2;bank['contractions']=report['rules'];path=ROOT/'graphs-v2.axcg.json'
    with path.open('x',encoding='utf8') as f:json.dump(bank,f,separators=(',',':'),sort_keys=True)
    print(path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
