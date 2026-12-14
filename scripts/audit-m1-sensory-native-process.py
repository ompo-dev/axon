"""Test the standalone serving process and measure Windows working set."""
import csv
import ctypes as c
import ctypes.wintypes as wt
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

ROOT=Path('.axon-memory/m1-grounded-language-20261211')

class Counters(c.Structure):
    _fields_=[('cb',wt.DWORD),('PageFaultCount',wt.DWORD)]+[(n,c.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]

def ram(pid):
    op=c.windll.kernel32.OpenProcess;op.argtypes=[wt.DWORD,wt.BOOL,wt.DWORD];op.restype=wt.HANDLE
    fn=c.windll.psapi.GetProcessMemoryInfo;fn.argtypes=[wt.HANDLE,c.POINTER(Counters),wt.DWORD]
    close=c.windll.kernel32.CloseHandle;close.argtypes=[wt.HANDLE];h=op(0x410,False,pid)
    if not h:raise OSError('OpenProcess')
    try:
        v=Counters();v.cb=c.sizeof(v)
        if not fn(h,c.byref(v),v.cb):raise OSError('GetProcessMemoryInfo')
        return dict(working_set_bytes=v.WorkingSetSize,peak_working_set_bytes=v.PeakWorkingSetSize,private_commit_bytes=v.PagefileUsage)
    finally:close(h)

def main():
    exe=ROOT/'sensory-memory-probe.exe';bank=ROOT/'sensory-packed-bank.bin';path=ROOT/'pira-test.csv';assert hashlib.sha256(path.read_bytes()).hexdigest()=='29013cdc302139e18f0610d549321b203b1cb01bf901e90f796a24bb58d78841'
    with path.open(encoding='utf-8-sig',newline='') as f:rows=[r for r in csv.DictReader(f) if all(r[k].strip() for k in ('question_pt_origin','question_pt_paraphase','answer_pt_origin'))]
    start=time.perf_counter();p=subprocess.Popen([str(exe.resolve()),'--serve',str(bank.resolve())],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding='utf-8',bufsize=1)
    try:
        assert p.stdout.readline().strip()=='READY';startup=(time.perf_counter()-start)*1000;before=ram(p.pid);correct=accepted=0;latencies=[];wall=[]
        for j,r in enumerate(rows):
            q=r['question_pt_paraphase'].replace('\r',' ').replace('\n',' ');t=time.perf_counter();p.stdin.write(q+'\n');p.stdin.flush();line=p.stdout.readline().rstrip('\n');wall.append((time.perf_counter()-t)*1000)
            if line=='ABSTAIN':continue
            status,idx,elapsed,answer=line.split('\t',3);assert status=='RECALLED';accepted+=1;correct+=int(int(idx)==j);latencies.append(float(elapsed))
            assert answer==rows[int(idx)]['answer_pt_origin'].replace('\r',' ').replace('\n',' ').replace('\t',' ')
        after=ram(p.pid);assert (accepted,correct)==(172,170)
        print(json.dumps(dict(event='native_process',n=len(rows),accepted=accepted,correct=correct,startup_ms=startup,median_recall_ms=statistics.median(latencies),median_roundtrip_ms=statistics.median(wall),before=before,after=after,bank_bytes=bank.stat().st_size,exe_bytes=exe.stat().st_size)),flush=True)
    finally:
        if p.poll() is None:p.stdin.write('/exit\n');p.stdin.flush();p.wait(timeout=5)
    assert p.returncode==0

if __name__=='__main__':main()
