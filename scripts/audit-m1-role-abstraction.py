"""Learn variable-binding patterns from separately supplied HANS train data.

Training POS leaves induce a lexicon; inference sees only raw sentence
strings. Abstracted content variables retain identity across both strings.
No template/subcase/parse tree is used as an inference feature. HANS eval
was already consumed by 14.132; this is diagnostic, not a fresh reserve.
Held-out subcases test transfer beyond the supplied construction families.
"""
import csv,hashlib,io,json,re,statistics,time
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path('.axon-memory/m1-entailment-v1')
LEAF=re.compile(r'\(([^()\s]+) ([^()\s]+)\)')

def read(name,sha):
    b=(ROOT/name).read_bytes();assert hashlib.sha256(b).hexdigest()==sha
    return list(csv.DictReader(io.StringIO(b.decode()),delimiter='\t'))

def learn_lexicon(rows,coarse=False):
    counts=defaultdict(Counter)
    for r in rows:
        for key in ('sentence1_parse','sentence2_parse'):
            for tag,word in LEAF.findall(r[key]):
                if coarse:tag='NN' if tag.startswith('NN') else 'VB' if tag.startswith('VB') else tag
                counts[word.casefold()][tag]+=1
    # Reject ambiguous POS classifications instead of choosing one silently.
    return {w:c.most_common(1)[0][0] for w,c in counts.items() if c.most_common(1)[0][1]==sum(c.values())}

def fingerprint(p,h,lex,mode):
    p=p.casefold().split();h=h.casefold().split();bindings={}
    def part(xs):
        out=[]
        for w in xs:
            tag=lex.get(w,'?')
            abstract=(tag.startswith('NN') and mode!='raw') or (tag.startswith('VB') and mode=='noun-verb')
            if abstract:
                if w not in bindings:bindings[w]=len(bindings)
                out.append('@'+tag+':'+str(bindings[w]))
            else:out.append(w)
        return tuple(out)
    return (part(p),part(h))

def build(rows,mode,coarse=False):
    lex=learn_lexicon(rows,coarse);rules=defaultdict(Counter)
    for r in rows:
        k=fingerprint(r['sentence1'],r['sentence2'],lex,mode);rules[k][r['gold_label']]+=1
    bank={k:next(iter(c)) for k,c in rules.items() if len(c)==1 and sum(c.values())>=5}
    return lex,bank,len(rules)

def test(rows,lex,bank,mode):
    n=len(rows);emitted=correct=0;times=[];groups=defaultdict(Counter)
    for r in rows:
        t=time.perf_counter_ns();v=bank.get(fingerprint(r['sentence1'],r['sentence2'],lex,mode));times.append((time.perf_counter_ns()-t)/1000)
        g=groups[r['heuristic']];g['n']+=1
        if v is not None:emitted+=1;g['emitted']+=1
        if v==r['gold_label']:correct+=1;g['correct']+=1
    return dict(n=n,emitted=emitted,correct=correct,coverage=emitted/n,accuracy=correct/n,precision=correct/emitted if emitted else None,median_us=statistics.median(times),groups=dict(groups))

def main():
    out=ROOT/'role-abstraction.json';assert not out.exists()
    train=read('hans-train.tsv','49245bd5fdb0b185dcbfbf48f0f16513c62ad5bc9fad0b8800dc48d6818ee5cf');evaluation=read('hans.tsv','c55b62feef9913070e88f38938dc2492018c945ac81f70139346472494124e79');assert len(train)==len(evaluation)==30000
    families=sorted({r['subcase'] for r in train},key=lambda s:hashlib.sha256(('axon-role-314:'+s).encode()).digest());hold=set(families[:6]);fit=[r for r in train if r['subcase'] not in hold];reserve=[r for r in evaluation if r['subcase'] in hold];assert len(reserve)==6000
    pairs={(r['sentence1'].casefold(),r['sentence2'].casefold()) for r in train};fresh=[r for r in evaluation if (r['sentence1'].casefold(),r['sentence2'].casefold()) not in pairs]
    reports=[]
    for mode in ('raw','noun','noun-verb'):
        lex,bank,candidates=build(train,mode);full=test(evaluation,lex,bank,mode);unseen=test(fresh,lex,bank,mode)
        limited,lbank,lc=build(fit,mode);transfer=test(reserve,limited,lbank,mode)
        report=dict(mode=mode,lexicon=len(lex),rules=len(bank),candidates=candidates,all=full,fresh_pairs=unseen,heldout_families=transfer,heldout_rules=len(lbank));reports.append(report);print(json.dumps(report),flush=True)
        if mode=='noun-verb':
            artifact=dict(version=1,mode=mode,lexicon=lex,rules=[[list(p),list(h),label] for (p,h),label in sorted(bank.items())]);path=ROOT/'role-bank.json'
            with path.open('x',encoding='utf8') as f:json.dump(artifact,f,separators=(',',':'))
            print('artifact',path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(heldout=sorted(hold),reports=reports),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)

def coarse_run():
    # Follow-up diagnostic: collapse inflectional POS variants using only
    # training annotations. The prior eval is consumed; no fresh claim.
    out=ROOT/'role-abstraction-coarse.json';assert not out.exists()
    train=read('hans-train.tsv','49245bd5fdb0b185dcbfbf48f0f16513c62ad5bc9fad0b8800dc48d6818ee5cf');evaluation=read('hans.tsv','c55b62feef9913070e88f38938dc2492018c945ac81f70139346472494124e79')
    hold=set(json.loads((ROOT/'role-abstraction.json').read_bytes())['heldout']);fit=[r for r in train if r['subcase'] not in hold];reserve=[r for r in evaluation if r['subcase'] in hold]
    reports=[]
    for mode in ('noun','noun-verb'):
        lex,bank,candidates=build(train,mode,True);limited,lbank,lc=build(fit,mode,True)
        report=dict(mode=mode,lexicon=len(lex),rules=len(bank),candidates=candidates,all=test(evaluation,lex,bank,mode),heldout_families=test(reserve,limited,lbank,mode));reports.append(report);print(json.dumps(report),flush=True)
        if mode=='noun-verb':
            path=ROOT/'role-bank-coarse.json'
            with path.open('x',encoding='utf8') as f:json.dump(dict(version=1,mode=mode,lexicon=lex,rules=[[list(p),list(h),label] for (p,h),label in sorted(bank.items())]),f,separators=(',',':'))
            print('artifact',path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    with out.open('x',encoding='utf8') as f:json.dump(dict(heldout=sorted(hold),reports=reports),f,separators=(',',':'))
    print('sha256',hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    import sys
    (coarse_run if '--coarse' in sys.argv else main)()
