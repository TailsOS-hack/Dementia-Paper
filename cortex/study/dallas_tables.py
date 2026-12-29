"""Read only pinned summary measurements in an isolated local process.

Run with CPython 3.12 and openpyxl 3.1.5. The inference process never loads
these tables. A private join occurs after scoring. No formula evaluation.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path


HASHES = {
    'participants.tsv':'d739c81d5728d2f2968f30dfcaeef1320f1f3d435f2c42ea26be2286ca239c75',
    'measures/guide.pdf':'69fb005e99ad6b8ad2d1867ca70b5e4dca6fb3acb1ae8432f4d70229df26b5b1',
    'measures/amyloid.xlsx':'4053a6b0e95e9c1fd8280a20061c0278b446e886c496aaf85ef108e299e82574',
    'measures/tau.xlsx':'e6716fa3061690e95589fe202d443e87eaa4663c105b1256140820d37006b2c2',
    'measures/structural.xlsx':'4de326963652a08a8b0ca5c2d9c2828b464ac10d6b279941faeee30a53b1b94f'
}
KIND = {
    'amyloid':('Amyloid','GlobalSUVR','MRItoAmyloid','AgePETAmy','Wave'),
    'tau':('Tau','TemporalMetaSUVR','MRItoTau','AgePETTau','wave'),
    'structural':('SubVolumes',None,None,None,'SubcorticalVolume-W')
}
N = {'amyloid':{1:295,2:180,3:76},'tau':{2:60,3:124},'structural':{1:464,2:295,3:190}}
TARGETS = ('Hippocampus','LatVent','ThalamusProper','Amygdala','InfLatVent')


def need(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(x):
    need(type(x) in (int,float) and math.isfinite(x),'Missing or invalid measurement')
    return float(x)


def select(wave,rows,kind,table):
    indicator,field,lag,age,_ = KIND[kind]
    seen = set()
    included = {}
    for row in rows:
        if row['S#'] is None:
            need(all(v in (None,'') for v in row.values()),'Unkeyed content')
            continue
        k=row['S#']
        need(type(k)==int and k in table and k not in seen and row['Wave']==wave,
             'Visit, key or repeated record mismatch')
        seen.add(k)
        need(row[indicator] in (1,2,3),'Unexpected availability code')
        if row[indicator]!=1:
            continue
        mri = table[k][f'AgeMRI_W{wave}']
        if kind=='structural':
            need(mri!='n/a','Unmatched structural visit')
            out = {r:[number(row[side+r+'Vol']) for side in ('Lh','Rh')] for r in TARGETS}
            # Do not silently drop a zero estimate in either method.
            need(all(x>=0 for pair in out.values() for x in pair),'Invalid volume')
        else:
            pet = table[k][f'{age}_W{wave}']
            need(pet!='n/a','Unmatched PET record')
            value,offset = number(row[field]),abs(number(row[lag]))
            need(value>0 and offset<10,'Invalid summary value')
            if mri!='n/a':
                need(abs(abs(int(pet)-int(mri))-offset)<=1.05,'Visit lag mismatch')
            out = dict(value=value,years=offset)
        included[k]=out
    if age is not None:
        expected = {k for k,r in table.items() if r[f'{age}_W{wave}']!='n/a'}
        need(set(included)==expected,'Summary and roster counts disagree')
    return included


def read_tables(root):
    import openpyxl
    need(openpyxl.__version__=='3.1.5','Check the workbook reader version')
    for key,value in HASHES.items():
        need(sha(root/key)==value,'Pinned release changed')
    with (root/'participants.tsv').open() as f:
        roster=list(csv.DictReader(f,delimiter='\t'))
    table = {int(r['participant_id'][4:]):r for r in roster}
    need(len(table)==len(roster)==464,'Repeated or missing participant')
    records={}
    flow=Counter()
    for kind,(_,_,_,_,prefix) in KIND.items():
        path=root/f'measures/{kind}.xlsx'
        book=openpyxl.load_workbook(path,read_only=True,data_only=True,keep_links=False)
        try:
            for wave,expected in N[kind].items():
                sheet=book[prefix+str(wave)]
                source=sheet.iter_rows(values_only=True)
                h=next(source)
                fields = [k for k in h if k is not None]
                need(len(fields)==len(set(fields)),'Duplicated column')
                rows=(dict(zip(h,r,strict=True)) for r in source)
                kept=select(wave,rows,kind,table)
                need(len(kept)==expected,'Unexpected measurement coverage')
                for pid,value in kept.items():
                    key=f'{kind}_W{wave}_'
                    flow[key+'source']+=1
                    person=table[pid]
                    if person[f'AgeMRI_W{wave}']=='n/a':
                        flow[key+'no_same_wave_mri']+=1
                        continue
                    if kind!='structural' and value['years']>1.:
                        flow[key+'outside_one_year']+=1
                        continue
                    k=person['participant_id']+'/'+str(wave)
                    records.setdefault(k,{})[kind]=value
                    flow[key+'linked']+=1
        finally:
            book.close()
    return dict(flow=dict(flow),values=records,inputs=HASHES,method=sha(Path(__file__)),
                reader=openpyxl.__version__)


def extract(root):
    os.umask(0o077)
    need(not root.resolve().is_relative_to(Path(__file__).resolve().parents[2]),'Private folder only')
    result=read_tables(root)
    path=root/'linked.json'
    if path.exists():
        need(json.loads(path.read_text())==result,'Changed linkage. Use a new folder.')
    else:
        with path.with_suffix('.tmp').open('x') as f:
            json.dump(result,f,allow_nan=False,sort_keys=True,indent=2)
        path.with_suffix('.tmp').replace(path)
    print(result['flow'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    extract(cli.parse_args().root)
