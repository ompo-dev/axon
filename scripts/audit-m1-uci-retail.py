"""Replay the inherited winner procedure on independently collected UCI transactions."""
import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
from xml.etree.ElementTree import iterparse
from zipfile import ZipFile

ARCHIVE_SHA = 'f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b'
SEED_SHA = 'f08596267d0a7bb24f99ddd4b4fefbd2650de4876623c0f17510a77181f80c82'
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False)


def partitions(archive, output):
    workbook = output/'workbook.xlsx'
    with ZipFile(archive) as z, z.open('Online Retail.xlsx') as source, workbook.open('xb') as dest:
        while data := source.read(1_000_000):
            dest.write(data)
    with ZipFile(workbook) as z, z.open('xl/worksheets/sheet1.xml') as sheet:
        # Fixed windows spaced apart chronologically. Row 1 is the header.
        windows = [list() for _ in range(32)]
        for _, row in iterparse(sheet, events=('end',)):
            if row.tag != NS+'row':
                continue
            index = int(row.attrib['r']) - 2
            window, offset = divmod(index, 12000)
            if index >= 0 and window >= len(windows):
                break
            if index >= 0 and offset < 224:
                cells = {c.attrib['r'][0]: c.findtext(NS+'v') for c in row
                         if c.attrib.get('t','n') == 'n' and c.attrib['r'][0] in 'DFG'}
                if all(cells.get(k) is not None for k in 'DFG'):
                    amount = Decimal(cells['F'])*100
                    if amount == amount.to_integral_value():
                        windows[window].append((f"UCI-{int(cells['G'])}",int(cells['D']),int(amount)))
            row.clear()
    return windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('binary', type=Path)
    parser.add_argument('number', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if sha(args.archive) != ARCHIVE_SHA or sha(args.number) != SEED_SHA:
        raise ValueError('expected the UCI release and the frozen v4 seed')
    out = args.output.resolve()
    out.mkdir()
    windows = partitions(args.archive, out)
    inputs, refs = [], []
    for i, rows in enumerate(windows):
        if not rows:
            continue
        work = out/f'window-{i}'
        work.mkdir()
        file = work/'orders.csv'
        headers = ('cliente','quantidade','preco') if i%2==0 else ('valor-unitario','comprador','unidades')
        with file.open('x',encoding='utf8',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for name, units, pennies in rows:
                writer.writerow([name,units,pennies] if i%2==0 else [pennies,name,units])
        request = work/'request.json'
        save(request, dict(csv=file.name,text='destaque agrupe dados'))
        # Oracle re-reads the emitted CSV to test lexical/header transport too.
        totals, last = defaultdict(int), {}
        with file.open(encoding='utf8',newline='') as f:
            for j, r in enumerate(csv.DictReader(f)):
                customer = r.get('cliente',r.get('comprador'))
                q = int(r.get('quantidade',r.get('unidades')))
                p = int(r.get('preco',r.get('valor-unitario')))
                totals[customer] += q*p
                last[customer] = j
        winner = max(totals, key=lambda k:(totals[k],last[k]))
        ident = work.name
        inputs.append(dict(id=ident, sha256=sha(file), rows=len(rows), negative=sum(q<0 for _,q,_ in rows)))
        refs.append(dict(id=ident, expected=[winner,totals[winner]]))
    save(out/'freeze.json',dict(source=ARCHIVE_SHA, code=sha(Path(__file__)), number=SEED_SHA,
        binary=sha(args.binary), windows=inputs, references=refs,
        attribution='Daqing Chen (2015), Online Retail, UCI, CC BY 4.0, DOI 10.24432/C5BW33'))
    outcomes = []
    for r in refs:
        work = out/r['id']
        command = [args.binary.resolve(),'file-request',args.number.resolve(),work/'birth',
                   work/'request.json',work/'response.json']
        raw = subprocess.check_output(command,cwd=work,timeout=45)
        got = json.loads(raw)
        if got['teacher_queries'] or not got['seed_unchanged'] or sha(args.number) != SEED_SHA:
            raise ValueError('inference changed number or queried a teacher')
        outcomes.append(dict(id=r['id'], expected=r['expected'], actual=got['actual'],
                             status=got['status'], error=got['error']))
    save(out/'outcomes.json',outcomes)
    print(json.dumps(dict(windows=len(windows), evaluated=len(inputs),
                          rows=sum(r['rows'] for r in inputs),
                          returns=sum(r['negative'] for r in inputs),
                          windows_with_returns=sum(bool(r['negative']) for r in inputs),
                          correct=sum(r['expected']==r['actual'] for r in outcomes),
                          raw_sha=sha(out/'outcomes.json'))),flush=True)

if __name__ == '__main__':
    main()
