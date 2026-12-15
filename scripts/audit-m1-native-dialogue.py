"""Native process, durable journal, real question/document competition."""
import importlib.util
import json
import sys
import tempfile
import subprocess
import time
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('sentences',Path(__file__).with_name('audit-m1-semantic-sentences.py'))
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);g=s.g

def run(exe,policy,journal,commands):
    inp=''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in commands)
    p=subprocess.run([str(exe),'session',str(policy),str(journal)],input=inp,encoding='utf-8',capture_output=True,check=True)
    out=[json.loads(v) for v in p.stdout.splitlines()];assert len(out)==len(commands),p.stderr
    return out

def main(exe,policy):
    rng=np.random.default_rng(20261211+1081);dev=g.load('dev');rows=[];seen=set()
    for i in rng.permutation(len(dev)):
        r=dev[i]
        if r[1] not in seen and len(r[1].encode())<=4096 and len(r[2].encode())<=2048:
            rows.append(r);seen.add(r[1])
        if len(rows)==200:break
    assert len(rows)==200
    start=time.perf_counter();hits=correct=answered=abstained=errors=0;examples=[]
    with tempfile.TemporaryDirectory(prefix='axon-native-dialogue-') as tmp:
        for i in range(0,len(rows),25):
            batch=rows[i:i+25];journal=Path(tmp)/f'episode-{i}.axep';commands=[]
            for j,r in enumerate(batch):commands.append(dict(op='observe',source=str(j),document=str(j),event='initial',time=1,text=r[1]))
            out=run(exe,policy,journal,commands);ids=[v['id'] for v in out]
            # Each query opens the same journal in a new process; revision and
            # restoration use new events, with no access to gold answers.
            for j,r in enumerate(batch):
                commands=[dict(op='ask',question=r[2]),dict(op='retract',id=ids[j],source=str(j),event='remove'),dict(op='ask',question=r[2]),dict(op='observe',source=str(j),document=str(j),event='restore',time=2,text=r[1])]
                good,removed,bad,restored=run(exe,policy,journal,commands);assert 'id' in removed and 'id' in restored;ids[j]=restored['id']
                errors+=int(good.get('status')=='error')+int(bad.get('status')=='error')
                abstained+=bad.get('status')=='abstain'
                if good.get('status')!='evidence':continue
                answered+=1;e=good['evidence'];src=int(e['source']);assert batch[src][1].encode()[e['start']:e['end']].decode()==e['text'];hits+=src==j
                ok=src==j and bool(s.evidence((r[0],e['text'],r[2],r[3],r[4]))[1].any());correct+=ok
                if ok and len(examples)<3:examples.append(dict(question=r[2],answer=e['text']))
        # Verify conflicting sources and correction after restart independently
        # of the corpus; baseline policy used so gate calibration cannot mask it.
        baseline=Path(tmp)/'base.json';subprocess.run([str(exe),'init',str(baseline)],check=True,capture_output=True)
        journal=Path(tmp)/'conflict.axep';q='Qual código da estação Aurora?';a='O código da estação Aurora é 120.';b='O código da estação Aurora é 720.'
        out=run(exe,baseline,journal,[dict(op='observe',source='sensor-a',document='aurora',event='1',time=1,text=a),dict(op='observe',source='sensor-b',document='aurora',event='1',time=1,text=b),dict(op='ask',question=q)])
        assert out[-1]['status']=='ambiguous';assert len({v['source'] for v in out[-1]['evidence']})==2
        out=run(exe,baseline,journal,[dict(op='retract',id=out[0]['id'],source='sensor-a',event='2'),dict(op='ask',question=q)])
        assert out[-1]['status']=='evidence' and out[-1]['evidence']['text']==b
    g.emit(event='native_dialogue',questions=len(rows),documents_per_query=25,answered=answered,source_correct=hits,correct_evidence=correct,absent_source_abstention=abstained,errors=errors,seconds=time.perf_counter()-start,restart_conflict_contract=True,examples=examples)

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
