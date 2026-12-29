"""WHV-L1. Verify the open PT010 archive and keep one clean T1 per person.

Noncommercial research only. See docs/whole-volume/brainlat-development.md.
No credential, upload, request form, additional imaging collection or test split.
The command defaults to local verification. Each network phase is explicit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import time
from urllib import parse, request
import zipfile

from cortex.study.cache import private
from cortex.study.prepare import digest, require


VERSION = '2a317d7e545b5afd55fb80f33b295775d998b85b'
PREFIX = 'PT010_BrainLat/'
API = f'https://huggingface.co/api/datasets/FOMO-MRI/FOMO260K/tree/{VERSION}/{PREFIX[:-1]}'
RAW = f'https://huggingface.co/datasets/FOMO-MRI/FOMO260K/resolve/{VERSION}/{PREFIX}'
TABLES = {
    'participants.tsv':'c8e3c5ff2584340be67ad8b95ed57bd8bfdf47b4941940f3ce74527b49f0f76b',
    'mapping.tsv':'45dd57fc447ffadb372480646313045f9689c082db6c19b57ebf520ea4f9a573',
    'mri_info.tsv':'8b327ca08b61b9fd04bfe55dbf0453416075c1201e5e1c9ebdb82903a862fb72',
    'LICENSE.txt':'91e66d50b8e6f587e5814d3cb3cb0a69bdc11e8c8a3c308b2e0e798cebad25d3'
}
ARCHIVES = 'cb7917fba20078e07670156c27cd9b6f4b440e7c1750b48844a9ee4b0a5da082'
CENTERS = ('AR','CLA','CLB','COA','COB','MXA','MXB','PE')
SELECTED = ('COB','CLB')
UPDATED = 'BrainLat_dataset_NewIDs'
TARGETS = {'CN':0, 'AD':1}
MAX_OBJECT = 155_000_000
MAX_T1 = 90_000_000
MAX_RAW = 220_000_000


def sha(b):
    return hashlib.sha256(b).hexdigest()


def packed(v):
    return json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def ident(path):
    return bool(re.fullmatch('[a-f0-9]{64}',path))


def store(path,content):
    """Don't replace an earlier file. Restrict private data even on interruption."""
    require(not path.is_symlink() and not path.parent.is_symlink(),'Unexpected link')
    if path.exists():
        require(digest(path)==sha(content),'Changed record at destination')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
            os.link(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def trusted(uri):
    u=parse.urlparse(uri)
    host=u.hostname or ''
    require(u.scheme=='https' and u.username is None and u.password is None
            and u.port in (None,443) and
            (host in ('huggingface.co','cdn-lfs.huggingface.co') or host.endswith('.hf.co')),
            'Unexpected download endpoint')


class Redirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        trusted(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def download(uri,limit):
    trusted(uri)
    session=request.build_opener(Redirect)
    for n in range(5):
        try:
            req=request.Request(uri,headers={'User-Agent':'Cortex academic research intake/1.0'})
            with session.open(req,timeout=105) as response:
                trusted(response.geturl())
                require(response.status==200,'Unexpected status')
                data=response.read(limit+1)
                require(0<len(data)<=limit,'Invalid object length')
                return data,response.headers.get('Link','')
        except OSError as exc:
            code=getattr(exc,'code',0)
            if code in (401,403,404,451) or n==4:
                raise RuntimeError(f'Public retrieval failed with status {code}') from None
            pause=int(exc.headers.get('Retry-After','0')) if code==429 else 0
            time.sleep(max(2**(n+1),pause))


def filemap(records):
    """Pin the sorted path-length-digest tuples, independent of listing order."""
    listing={}
    for item in records:
        path=item['path']
        require(path.startswith(PREFIX),'Wrong release component')
        if item['type']!='file':
            require(item['type']=='directory','Unexpected inventory type')
            continue
        if path.count('/')<2:
            require(path[len(PREFIX):] in TABLES,'Unknown source table')
            continue
        key=path[len(PREFIX):]
        require(re.fullmatch(r'sub-\d+/ses-\d+\.zip',key) and key not in listing,
                'Ambiguous release session')
        size,h=item['size'],item['lfs']['oid']
        require(0<size==item['lfs']['size']<=MAX_OBJECT and ident(h),'Invalid archive metadata')
        listing[key]=(size,h)
    canonical=sorted((PREFIX+k,n,h) for k,(n,h) in listing.items())
    require(len(listing)==len({h for n,h in listing.values()})==592 and
            sha(packed(canonical))==ARCHIVES,'The archive inventory differs from the fixed release')
    return listing


def metadata(folder):
    for name,value in TABLES.items():
        path=folder/name
        if not path.exists():
            data,_=download(RAW+name,1_000_000)
            require(sha(data)==value,'Different release table')
            store(path,data)
    tree=folder/'tree.json'
    if tree.exists():
        return
    listing=[]
    uri=API+'?recursive=true&limit=1000'
    for _ in range(10):
        require(uri.startswith(API+'?'),'Unexpected pagination route')
        data,link=download(uri,2_000_000)
        listing.extend(json.loads(data))
        next_page=re.search(r'<([^>]+)>;\s*rel="next"',link)
        if not next_page:
            break
        uri=next_page[1]
    filemap(listing)
    store(tree,packed(listing))


def table(folder,name):
    path=folder/name
    require(not path.is_symlink() and digest(path)==TABLES[name],'Unexpected source document')
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def link(people,headers,mapping):
    """Verify both name spaces, source codes, exact sessions and T1 aliases."""
    info={v['participant_id']:v for v in people}
    mri={v['filename']:v for v in headers}
    require(len(info)==len(people) and len(mri)==len(headers)==len(mapping)==
            len({v['new_path'] for v in mapping}),'Duplicate identity or record')
    paths=defaultdict(list)
    t1=defaultdict(list)
    for row in mapping:
        k=row['participant_id']
        s=row['session_id']
        path=row['new_path']
        name=row['new_filename']
        require(k in info and path in mri and re.fullmatch(r'sub-\d+',k)
                and re.fullmatch(r'ses-\d+',s),'Unlinked record')
        require(k==mri[path]['participant_id'] and s==mri[path]['session_id']==info[k]['session_id']
                and row['modality'] in ('anat','dwi') and
                path==f"{k}/{s}/{row['modality']}/{name}" and
                re.fullmatch(r'[A-Za-z_0-9.-]+\.nii\.gz',name),'Different session or path')
        paths[k].append(path.split('/',1)[1])
        if name.endswith('_T1w.nii.gz'):
            require(row['modality']=='anat','Non-anatomical source')
            t1[k].append(row)
    seen=set()
    out=[]
    for k,views in t1.items():
        p=info[k]
        require(all(len(r['old_path'].split('/'))==4 for r in views),'Missing source path')
        code={r['old_path'].split('/')[1] for r in views}
        require(len(code)==1 and len(views) in (1,2),'Inconsistent source grouping')
        original=next(iter(code))
        match=re.fullmatch(r'sub-([A-Z]{2,3})\d+',original)
        require(match and match[1] in CENTERS and original not in seen,'Unresolved source identity')
        seen.add(original)
        center=match[1]
        views.sort(key=lambda r:r['old_path'].split('/')[0]!=UPDATED)
        require([r['old_path'].split('/')[0] for r in views]==[UPDATED,center][:len(views)],
                'Missing or repeated source tree')
        if p['group'] not in TARGETS:
            continue
        original_names={r['old_filename'] for r in views}
        name=views[0]['old_filename']
        require(original_names=={name} and name.split('_')[0]==original and
                all(r['old_path'].split('/')[1:]==[original,'anat',name] for r in views),
                'Unresolved anatomical alias')
        fields=('Modality','MagneticFieldStrength','Manufacturer','MRAcquisitionType','SliceThickness')
        a=mri[views[0]['new_path']]
        require(all(mri[r['new_path']][f]==a[f] for f in fields for r in views)
                and a['Modality'] in ('','MR') and a['MRAcquisitionType'] in ('','3D'),
                'Conflicting T1 acquisition data')
        age=float(p['age']) if p['age'] else None
        require(p['sex'] in ('F','M') and (age is None or 18<=age<=110),'Unexpected demographics')
        out.append(dict(key=k+'/'+p['session_id']+'.zip',paths=[r['new_path'] for r in views],
                        members=sorted(paths[k]),center=center,y=TARGETS[p['group']],age=age,
                        sex=p['sex'],field=a['MagneticFieldStrength'],vendor=a['Manufacturer'],
                        acquisition=a['MRAcquisitionType'],real=('_real' in name or '-real' in name)))
    return out,len(t1),sum(map(len,t1.values()))


def group_filter(records):
    counts=Counter((v['center'],v['y']) for v in records)
    return sorted(c for c in CENTERS if min(counts[c,y] for y in (0,1))>=10)


def roster(folder):
    notice=folder/'LICENSE.txt'
    tree=folder/'tree.json'
    require(not notice.is_symlink() and digest(notice)==TABLES['LICENSE.txt']
            and not tree.is_symlink(),'Missing or changed release notice')
    files=filemap(json.loads(tree.read_bytes()))
    tables=[table(folder,f) for f in ('participants.tsv','mri_info.tsv','mapping.tsv')]
    group,n,m=link(*tables)
    require(list(map(len,tables))==[592,2211,2211] and n==587 and m==1173 and
            len(group)==404 and group_filter(group)==sorted(SELECTED)
            and Counter(q['y'] for q in group)=={0:177,1:227},'Wrong population')
    for r in group:
        r['size'],r['archive']=files[r['key']]
    require(sum(r['size'] for r in group)==16_287_014_852 and
            sum(r['age'] is not None for r in group)==385,'Wrong inventory or missingness')
    order=sorted(group,key=lambda v:v['archive'])
    for i,v in enumerate(order):
        v['index']=i
    return order


def clean(data):
    """Remove text fields and extension contents without changing the intensity array."""
    require(0<len(data)<=MAX_T1,'Unexpected T1 size')
    with gzip.GzipFile(fileobj=io.BytesIO(data),mode='rb') as f:
        buf=bytearray(f.read(MAX_RAW+1))
    require(352<len(buf)<=MAX_RAW and buf[344:348]==b'n+1\0','Expected single-file NIfTI-1')
    endian='<' if struct.unpack_from('<i',buf)[0]==348 else '>'
    require(struct.unpack_from(endian+'i',buf)[0]==348,'Bad NIfTI header')
    pos=struct.unpack_from(endian+'f',buf,108)[0]
    require(352<=pos<len(buf) and pos==int(pos),'Bad NIfTI offset')
    for start,end in [(4,32),(148,252),(328,344),(348,int(pos))]:
        buf[start:end]=b'\0'*(end-start)
    return bytes(buf)


def extract(row,data):
    require(len(data)==row['size'] and sha(data)==row['archive'],'Release digest mismatch')
    names=[p.split('/',1)[1] for p in row['paths']]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files=[s for s in archive.infolist() if not s.is_dir()]
        require(len(files)==len(set(m.filename for m in files)) and
                sorted(m.filename for m in files)==row['members'],'Unexpected members')
        require(1<=len(names)<=2 and len(names)==len(set(names)) and
                set(names)=={s.filename for s in files if s.filename.endswith('_T1w.nii.gz')},
                'Different T1 inventory')
        require(all(0<archive.getinfo(k).file_size<=MAX_T1 for k in names),'Invalid member size')
        # No extraction to filesystem, no execution, no use of other modalities.
        source=[archive.read(n) for n in names]
    same=len(set(source))==1
    stripped=clean(source[0])
    agree=same or all(clean(k)==stripped for k in source[1:])
    record=dict(index=row['index'],archive=row['archive'],paths=row['paths'],
                objects=[sha(k) for k in source],equal=same,accepted=agree,
                clean=sha(stripped) if agree else None)
    return record,stripped if agree else None


def verify(row,folder,fetch=False):
    pos=row['index']
    dest=folder/f'{pos:04}.nii'
    path=folder/f'{pos:04}.json'
    require(not path.is_symlink() and not dest.is_symlink(),'Linked archive record')
    if fetch and not path.exists():
        blob,_=download(RAW+row['key'],row['size'])
        result,volume=extract(row,blob)
        if volume is not None:
            store(dest,volume)
        store(path,packed(result))
        del blob,volume
    receipt=json.loads(path.read_bytes())
    same=len(set(receipt['objects']))==1
    require(all(row[k]==receipt[k] for k in ('index','archive','paths')) and
            len(receipt['objects'])==len(row['paths']) and all(map(ident,receipt['objects']))
            and receipt['equal'] is same and isinstance(receipt['accepted'],bool)
            and (not same or receipt['accepted']),'Invalid T1 receipt')
    if receipt['accepted']:
        require(dest.is_file() and digest(dest)==receipt['clean'],'Image changed after acquisition')
    else:
        require(not dest.exists() and receipt['clean'] is None,'Quarantined record has an image')
    return receipt


def run(folder,mode):
    private(folder)
    require(not folder.is_symlink() and mode in ('metadata','fetch','verify'),'Invalid mode or folder')
    if mode!='verify':
        metadata(folder)
    records=roster(folder)
    if mode=='metadata':
        print('Verified the fixed tables and archive listing. No MRI retrieval.')
        return
    images=folder/'images'
    private(images)
    require(not images.is_symlink(),'Linked image store')
    with ThreadPoolExecutor(max_workers=3 if mode=='fetch' else 1) as pool:
        jobs=[pool.submit(verify,row,images,mode=='fetch') for row in records]
        try:
            results=[]
            for j in jobs:
                results.append(j.result())
                if len(results)%20==0:
                    print('Verified',len(results),'of',len(records),flush=True)
        except Exception:
            for j in jobs:
                j.cancel()
            raise
    require(len(results)==404==len(list(images.glob('*.json'))) and
            sum(a['accepted'] for a in results)==len(list(images.glob('*.nii'))),
            'Unexpected private files')
    print('BrainLat T1 audit complete. Cleared source records',sum(a['accepted'] for a in results))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('mode',nargs='?',choices=('metadata','fetch','verify'),default='verify')
    args=cli.parse_args()
    run(args.folder,args.mode)
