"""Frozen external retrieval pilot, not answer generation or temporal QA.

64 non-abstention questions selected by SHA256(question_id), independent of
scores and categories. Both already-defined memory policies; no tuning.
Only raw turn text, role, order and dates enter the Rust memory snapshot.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

spec=importlib.util.spec_from_file_location('native',Path(__file__).with_name('audit-m1-natural-memory-native.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
ROOT=Path('.axon-memory/m1-longmemeval-s-pilot-v1')
SHA='d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442'
SIZE=277383467
URL='https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json'


def source():
    ROOT.mkdir(exist_ok=True)
    path=ROOT/'source.json'
    if not path.exists():
        tmp=ROOT/'download.part'
        h=hashlib.sha256();size=0
        with urlopen(URL,timeout=60) as response,tmp.open('xb') as f:
            while block:=response.read(1024*1024):
                size+=len(block);assert size<=SIZE;h.update(block);f.write(block)
                if size//(32*1024*1024)!=(size-len(block))//(32*1024*1024):print('download',size,flush=True)
        assert size==SIZE and h.hexdigest()==SHA
        tmp.rename(path)
    raw=path.read_bytes();assert len(raw)==SIZE and hashlib.sha256(raw).hexdigest()==SHA
    return json.loads(raw)


def main():
    reserve='--reserve' in sys.argv
    abstention='--abstention' in sys.argv
    assert not (reserve and abstention)
    out=ROOT/('abstention-retrieval.json' if abstention else 'reserve.json' if reserve else 'pilot.json');assert not out.exists()
    data=source();assert len(data)==500
    ordered=sorted((r for r in data if not r['question_id'].endswith('_abs')),key=lambda r:hashlib.sha256(r['question_id'].encode()).digest())
    rows=[r for r in data if r['question_id'].endswith('_abs')] if abstention else ordered[64:] if reserve else ordered[:64]
    assert len(rows)==(30 if abstention else 406 if reserve else 64)
    tissue=a.a.t.ROOT/'tissue.axti';assert hashlib.sha256(tissue.read_bytes()).hexdigest()=='994a6bc21f650360c1c8074503c88b1af7b09a6424d83655dd1e0f6b03920555'
    exe=Path.home()/'OneDrive/Documents/GitHub/axon/target/release/examples/conversation_memory_probe.exe'
    results=[]
    for r in rows:
        ids=r['haystack_session_ids'];dates=r['haystack_dates'];sessions=r['haystack_sessions'];assert len(ids)==len(dates)==len(sessions)
        turns=[];by_turn={}
        for i,(sid,date,session) in enumerate(zip(ids,dates,sessions),1):
            for j,t in enumerate(session):
                key=f'{i}:{j}';by_turn[key]=sid
                turns.append(dict(id=key,session=i,speaker=t['role'],text=t['content'],date=date))
        gold=set(r['answer_session_ids']);assert gold and gold<=set(ids)
        snap=ROOT/('scratch-abstention.json' if abstention else 'scratch-reserve.json' if reserve else 'scratch.json')
        # The model accepts at most 4096 turns and 32768 bytes per turn.
        # Preserve the denominator: an over-budget history is a refusal.
        reason=None
        if len(turns)>4096 or any(len(t['text'].encode())>32768 for t in turns):reason='memory_budget'
        if sum(sum(len(t[k].encode()) for k in ('id','speaker','text','date')) for t in turns)>4*1024*1024:reason='memory_budget'
        # Preserve unsupported histories in the denominator, rather than
        # silently cleaning control characters rejected by the Rust codec.
        if any((ord(c)<32 or 127<=ord(c)<=159) and ord(c) not in (9,10,13) for t in turns for k in ('speaker','text','date') for c in t[k]):reason='invalid_control_character'
        if not reason:snap.write_text(json.dumps(dict(version=1,turns=turns),ensure_ascii=False,separators=(',',':')),encoding='utf8')
        for mode in ('baseline','contextual'):
            if reason:
                ranked=[];ms=None
            else:
                q='\t'+r['question'].replace('\n',' ').replace('\r',' ').replace('\t',' ')
                start=time.perf_counter()
                p=subprocess.run([str(exe),str(tissue.resolve()),str(snap.resolve())]+(['--contextual'] if mode=='contextual' else []),input=q+'\n/exit\n',capture_output=True,encoding='utf8',timeout=30)
                ms=(time.perf_counter()-start)*1000
                assert p.returncode==0,(r['question_id'],p.stderr)
                lines=p.stdout.splitlines();assert lines[0]==f'READY\t{len(turns)}'
                v=lines[1];assert v=='UNKNOWN' or v.startswith('EVIDENCE\t')
                ranked=[] if v=='UNKNOWN' else v.split('\t',1)[1].split()
                assert len(ranked)==len(set(ranked)) and set(ranked)<=set(by_turn)
            s5={by_turn[x] for x in ranked[:5]};s10={by_turn[x] for x in ranked[:10]}
            results.append(dict(id=r['question_id'],category=r['question_type'],mode=mode,n_turns=len(turns),all5=gold<=s5,all10=gold<=s10,hit5=bool(gold&s5),recall10=len(gold&s10)/len(gold),ms=ms,reason=reason,evidence_emitted=bool(ranked)))
        if len(results)%16==0:print('questions',len(results)//2,flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(results,f,separators=(',',':'))
    for mode in ('baseline','contextual'):
        for category in ['all']+sorted({r['category'] for r in results}):
            rs=[r for r in results if r['mode']==mode and (category=='all' or r['category']==category)]
            print(json.dumps(dict(mode=mode,category=category,n=len(rs),all5=sum(r['all5'] for r in rs),all10=sum(r['all10'] for r in rs),hit5=sum(r['hit5'] for r in rs),recall10=sum(r['recall10'] for r in rs)/len(rs),refused=sum(r['reason'] is not None for r in rs))),flush=True)
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
    if abstention:
        # This probe returns evidence, not answers. Nonempty retrieval is
        # not a false factual answer and empty retrieval is not QA success.
        for mode in ('baseline','contextual'):
            rs=[r for r in results if r['mode']==mode]
            print(json.dumps(dict(mode=mode,n=len(rs),evidence_emitted=sum(r['evidence_emitted'] for r in rs),no_evidence=sum(not r['evidence_emitted'] and r['reason'] is None for r in rs),input_refused=sum(r['reason'] is not None for r in rs),answer_abstention='not_measured')),flush=True)


if __name__=='__main__':main()
