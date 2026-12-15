"""Same executable protocol and data before/after incremental validation."""
import importlib.util
import json
import pathlib
import statistics
import time
spec=importlib.util.spec_from_file_location('integrated',pathlib.Path(__file__).with_name('audit-m1-integrated-session.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
def main():
    results=[]
    for repeat in range(3):
        p=a.Process(scope=1)
        try:
            turns=[];times=[];cpu=time.perf_counter()
            for i in range(4096):
                turn=dict(id=f'id{i}',session=2+i//256,speaker='observer',text=f'Event {i}: the red object moved to location {i%37}. A new observation with "quotes" and backslash \\.',date='2026-01-01')
                turns.append(turn);start=time.perf_counter();assert p.q('observe',turn=turn)=={'ok':True};times.append((time.perf_counter()-start)*1000)
            elapsed=(time.perf_counter()-cpu)*1000
            assert p.q('snapshot')==dict(version=1,turns=turns)
            assert not p.q('observe',turn=turns[-1])['ok']
            assert not p.q('revise',id='id100',text='x'*32769)['ok']
            assert p.q('snapshot')==dict(version=1,turns=turns)
            assert p.q('retract',id='id100')['ok'];turns.pop(100)
            new=dict(turns[-1],id='id100',text='reintroduced');assert p.q('observe',turn=new)['ok'];turns.append(new)
            assert p.q('revise',id='id100',text='updated\nvalue')['ok'];turns[-1]['text']='updated\nvalue'
            assert p.q('snapshot')==dict(version=1,turns=turns)
            row=dict(repeat=repeat,append_ms=elapsed,median_ms=statistics.median(times),first_quarter_ms=statistics.median(times[:1024]),last_quarter_ms=statistics.median(times[-1024:]),**a.ram(p.p.pid))
            results.append(row);print(json.dumps(row),flush=True)
        finally:p.close()
    print(json.dumps(dict(event='summary',**{k:statistics.median(r[k] for r in results) for k in ('append_ms','median_ms','first_quarter_ms','last_quarter_ms','working_set_bytes')})),flush=True)
if __name__=='__main__':main()
