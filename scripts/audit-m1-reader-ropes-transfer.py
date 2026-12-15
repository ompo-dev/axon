"""Evaluate the already frozen CoQA readers on independent ROPES validation.
No retraining or threshold changes. ROPES tests reasoning over paragraphs;
it is answerable-only, unlike the excluded SQuAD2 sample. Report lexical
extractability and exact/F1, not just correctness on extractable answers.
"""
import hashlib,importlib.util,json,statistics,sys,urllib.request
from pathlib import Path
s=importlib.util.spec_from_file_location('reader',Path(__file__).with_name('audit-m1-averaged-reader.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
REV='d59f1e2ee2b423d7c6ba71edd47fceb4158b07dd';SHA='5ad558e4089cbc1c0014fcd72f2bdfa3271d0a2ab04d19823ebba927323b6e26';OUT=a.ROOT/'ropes-transfer-v1'
def main():
    OUT.mkdir();manifest=json.loads((a.ROOT/'frozen.json').read_bytes());assert all(a.a.digest(a.ROOT/(m+'.axsr'))==v['sha256'] for m,v in manifest['models'].items());sys.path.insert(0,str(a.SOURCE/'.axon-memory/m1-grounded-language-20261211/arrow-cpu'));import pyarrow.parquet as pq
    a.a.coqa.ROOT=a.SOURCE/'.axon-memory/m1-coqa-reader-v1';seen={a.a.normalize(r['story']) for split in ('train','validation') for r in a.a.coqa.load(split)};protocol=dict(revision=REV,sha256=SHA,frozen_sha256=a.a.digest(a.ROOT/'frozen.json'),selection='All labeled validation rows, exclude exact normalized CoQA passages or duplicated context/question pairs. No labels in inference. Report full answerable split and extractable stratum.');a.a.save(OUT/'protocol.json',protocol)
    path=OUT/'validation.parquet';url=f'https://huggingface.co/datasets/allenai/ropes/resolve/{REV}/plain_text/validation-00000-of-00001.parquet'
    with urllib.request.urlopen(url,timeout=45) as f:b=f.read(109186)
    assert len(b)==109185 and hashlib.sha256(b).hexdigest()==SHA;path.write_bytes(b);raw=pq.read_table(path).to_pylist();rows=[];pairs=set()
    for r in raw:
        bg=r['background'];situ=r['situation'];text=bg+'\n'+situ;key=(a.a.normalize(text),a.a.normalize(r['question']));refs=r['answers']['text'];assert refs and all(isinstance(x,str) for x in refs)
        if key in pairs or any(a.a.normalize(x) in seen for x in (bg,situ,text)):continue
        pairs.add(key);rows.append(dict(id=r['id'],story=hashlib.sha256(text.encode()).hexdigest(),turn=r['id'],text=text,question=r['question'],history='',answer=refs[0],references=refs,impossible=False,extractable=any(' '+a.a.normalize(ref)+' ' in ' '+key[0]+' ' for ref in refs)))
    a.emit(event='source',raw=len(raw),selected=len(rows),extractable=sum(r['extractable'] for r in rows));assert rows;results=[];summaries=[]
    for mode,m in manifest['models'].items():
        preds=a.infer(a.ROOT/(mode+'.axsr'),rows)
        for suffix,t in [('',-10**9),('-calibrated',m['threshold'])]:
            values=a.scored(mode+suffix,'ropes',preds,t);results.extend(values)
            for family,flag in [('all',None),('extractable',True),('not_extractable',False)]:
                rs=[v for v,r in zip(values,rows) if flag is None or r['extractable']==flag];n=len(rs)
                if n:
                    s=dict(mode=mode+suffix,family=family,n=n,exact=sum(r['exact'] for r in rs),f1=statistics.mean(r['f1'] for r in rs),emitted=sum(r['emitted'] for r in rs),median_us=statistics.median(r['us'] for r in rs));summaries.append(s);a.emit(event='result',**s)
    a.emit(event='complete',sha256=a.a.save(OUT/'results.json',dict(protocol=protocol,summary=summaries,records=results)))
if __name__=='__main__':main()
