"""Compare serial and parallel arbitration on identical scoped observations.
Run from the original artifact worktree; --output points to a new directory.
The graph/frame fixture is synthetic. IPC timings include JSON and thread
startup. The benchmark does not measure energy or open-domain quality.
"""
import argparse,hashlib,importlib.util,json,os,statistics,time
from pathlib import Path
s=importlib.util.spec_from_file_location('arbitration',Path(__file__).with_name('audit-m1-evidence-arbitration.py'));a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--indexed',action='store_true');args=p.parse_args();out=args.output;out.mkdir();m=a.load('audit-m1-integrated-session');frame=out/'frames.json';a.save(frame,[[['@','is','based','in','[mask]'],'base',4]]);graph=Path('.axon-memory/m1-slog-v1/graphs-v4.axcg.json').resolve();assert hashlib.sha256(graph.read_bytes()).hexdigest()=='8279368694236b35c609e3ebcc175a2a36212578455759827eb42abc504aab37'
    os.environ.update(AXON_EVIDENCE_ARBITRATION='1',AXON_GRAPH_PATH=str(graph),AXON_FRAME_PATH=str(frame.resolve()));os.environ.pop('AXON_SPAN_READER_PATH',None)
    results=[];checks=0
    for n in (16,256,1024):
        modes=3 if args.indexed else 2;processes=[];timings={i:[] for i in range(modes)};reference={}
        try:
            for mode in range(modes):
                os.environ['AXON_PARALLEL_HYPOTHESES']=str(int(mode==1));os.environ['AXON_INDEXED_FRAMES']=str(int(mode==2));q=m.Process(scope=9999);processes.append(q)
                for i in range(n):q.observe(f'g{i:04}', 'Evelyn liked the clock.',speaker='alice')
                q.observe('frame','Acme is based in Porto Alegre.',speaker='alice');q.observe('conflict','Evelyn liked the cake.',speaker='bob')
            questions=[('What did Evelyn like?','alice'),('Acme is based in [mask]','alice'),('What did Evelyn like?','')]
            for repeat in range(4):
                for j in range(48):
                    question,speaker=questions[j%3]
                    for mode in (tuple((repeat+j+i)%modes for i in range(modes))):
                        q=processes[mode];start=time.perf_counter_ns();v=q.q('ask_traced',scope=1,speaker=speaker,question=question,k=1);us=(time.perf_counter_ns()-start)/1000;timings[mode].append(us);key=(j%3)
                        if key not in reference:reference[key]=v
                        assert v==reference[key],(n,mode,key,v);checks+=1
            assert reference[0]['response']['value']=='clock';assert reference[1]['response']['reports'][0][0]=='porto alegre';assert reference[2]['response']['kind']=='clarification'
            for mode,q in enumerate(processes):
                assert q.q('revise',id='conflict',text='Evelyn liked the clock.')['ok'];assert q.ask('What did Evelyn like?',k=1)['value']=='clock';checks+=1
                assert q.q('retract',id='conflict')['ok'];assert q.ask('What did Evelyn like?',k=1)['value']=='clock';checks+=1
            row=dict(graph_reports=n,checks=194*modes,serial_median_us=statistics.median(timings[0]),parallel_median_us=statistics.median(timings[1]),serial_p95_us=sorted(timings[0])[int(.95*len(timings[0]))],parallel_p95_us=sorted(timings[1])[int(.95*len(timings[1]))]);
            if args.indexed:row.update(indexed_median_us=statistics.median(timings[2]),indexed_p95_us=sorted(timings[2])[int(.95*len(timings[2]))])
            results.append(row);print(json.dumps(row),flush=True)
        finally:
            for q in processes:q.close()
    path=out/'results.json';a.save(path,dict(checks=checks,results=results));print(json.dumps(dict(checks=checks,sha256=hashlib.sha256(path.read_bytes()).hexdigest())),flush=True)
if __name__=='__main__':main()
