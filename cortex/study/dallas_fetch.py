"""WHV-D1 · verify an open release of defaced T1 scans and summary measures.

The only network requests are for specified objects from the pinned release.
No PET images, cognition workbooks, other series or second runs.
Use only required fields in the original roster. Ignore extra columns.
All acquisition and derivative records stay outside source control.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote

from cortex.study.cache import private, write_json
from cortex.study.harmony_fetch import fetch, checksum
from cortex.study.mind_fetch import read_blob
from cortex.study.prepare import require


VER = '1.3.0'
DOI = f'doi:10.18112/openneuro.ds004856.v{VER}'
RAW = f'https://raw.githubusercontent.com/OpenNeuroDatasets/ds004856/{VER}/'
TREE = f'https://api.github.com/repos/OpenNeuroDatasets/ds004856/git/trees/{VER}?recursive=1'
S3 = 'https://s3.amazonaws.com/openneuro.org/ds004856/'
COMMIT = '077d0a4e4f32b7c18e3628893a96708ef24e1178'
PATTERN = r'(sub-[A-Za-z0-9]+)/ses-wave([123])/anat/\1_ses-wave\2_acq-MPRAGE_run-1_T1w\.nii\.gz'
HASHES = {
    'README':'c48a1c5be7804ec57dd8f2747100fd12b84688d13b832ecf9fd633f81454ffab',
    'dataset_description.json':'9f876cd42d97aece654c40b5ee55a4ea6aae56c605dececb11491968bc9f5d63',
    'participants.json':'d148d7f5c39669b33ac8fd747da6effc89a92780bc4e4392c4cf8ea3f3ab24ce',
    'participants.tsv':'d739c81d5728d2f2968f30dfcaeef1320f1f3d435f2c42ea26be2286ca239c75'
}
DERIVATIVES = {
    'guide.pdf':'DLBS KTTK.pdf',
    'amyloid.xlsx':'derivatives/brainsummary/Template17_Amyloid.xlsx',
    'tau.xlsx':'derivatives/brainsummary/Template18_Tau.xlsx',
    'structural.xlsx':'derivatives/brainsummary/Template_Structural_MRI.xlsx'
}
COUNTS = {1:464,2:300,3:193}


def select(people, paths):
    table = {r['participant_id']:r for r in people}
    require(len(table)==len(people),'Repeated participant')
    choices = {}
    for path in paths:
        m = re.fullmatch(PATTERN,path)
        if not m:
            continue
        key = m[1],int(m[2])
        require(key not in choices and key[0] in table, 'Repeated or unlinked scan')
        choices[key] = path
    expected = {(pid,w) for pid,p in table.items() for w in COUNTS
                if p[f'AgeMRI_W{w}']!='n/a'}
    require(set(choices)==expected, 'Visit list does not match roster')
    return table,sorted(choices.items(),key=lambda r:(r[0][1],r[0][0]))


def metadata(root):
    for name,h in HASHES.items():
        require(checksum(root/name)==h, 'Pinned roster or data dictionary changed')
    info = json.loads((root/'dataset_description.json').read_text())
    require(info['License']=='CC0' and info['DatasetDOI']==DOI, 'Review source or permissions')
    tree = json.loads((root/'tree.json').read_text())
    require(tree['sha']==COMMIT and not tree['truncated'], 'Review tree version')
    entries = {r['path']:r for r in tree['tree']}
    with (root/'participants.tsv').open() as stream:
        people = list(csv.DictReader(stream,delimiter='\t'))
    table,chosen = select(people,entries)
    require(len(entries)==len(tree['tree']) and len(table)==464 and
            Counter(w for (_,w),_ in chosen)==COUNTS, 'Unexpected inventory')
    for (pid,w),path in chosen:
        person = table[pid]
        require(21<=int(person[f'AgeMRI_W{w}'])<=97 and person['Sex'] in ('m','f'),
                'Unexpected demographic coding')
        require(entries[path]['mode']=='120000' and entries[path[:-7]+'.json']['mode']=='100644',
                'Missing pointer or metadata')
    return table,chosen,entries


def download(root, name, path, entries, lower, upper):
    require(entries[path]['mode']=='120000','Unexpected content type')
    ref = fetch(RAW+quote(path),root/'pointers'/(name+'.txt'),2048)
    pointer = read_blob(ref,entries[path]).decode().strip().split('/')[-1]
    tag = re.fullmatch(r'(MD5E|SHA256E)-s([0-9]+)--([0-9a-f]{32,64})(\.nii\.gz|\.pdf|\.xlsx)',pointer)
    require(tag is not None and name.endswith(tag[4]), 'Unexpected checksum scheme or extension')
    size = int(tag[2])
    require(lower<=size<=upper, 'Unexpected object size')
    folder = 'images' if name.endswith('.nii.gz') else 'measures'
    dest = fetch(S3+quote(path),root/folder/name,size)
    require(dest.stat().st_size==size,'Object size mismatch')
    with dest.open('rb') as f:
        actual = hashlib.file_digest(f,dict(MD5E='md5',SHA256E='sha256')[tag[1]]).hexdigest()
    require(actual==tag[3],'Published checksum mismatch')
    return dict(file=name,digest=checksum(dest),provider=tag[1],size=size)


def transfer(root,i,item,entries):
    (pid,w),path = item
    side = path[:-7]+'.json'
    header = fetch(RAW+side,root/'sidecars'/f'{i:04}.json',4096)
    tags = json.loads(read_blob(header,entries[side]))
    for key in ('PatientName','PatientID','PatientBirthDate','PatientAddress','PatientTelephoneNumbers'):
        require(not tags.get(key),'Unexpected sidecar field. Stop for privacy review.')
    obj = download(root,f'{i:04}.nii.gz',path,entries,400000,110000000)
    return dict(obj,participant=pid,wave=w,sidecar=checksum(header))


def acquire(root, mode):
    private(root)
    for k in HASHES:
        fetch(RAW+k,root/k,260000)
    fetch(TREE,root/'tree.json',16000000)
    _,chosen,entries = metadata(root)
    for part in ('pointers','measures','sidecars','images'):
        private(root/part)
    sheets = [download(root,n,path,entries,1000,80000000) for n,path in DERIVATIVES.items()]
    print(f'Checked {len(sheets)} source documents and tables.',flush=True)
    work = list(enumerate(chosen))
    if mode=='probe':
        work = [next(r for r in work if r[1][0][1]==w) for w in COUNTS]
    scans = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(lambda r:transfer(root,*r,entries),work):
            scans.append(row)
            if len(scans)%20==0:
                print(f'Checked {len(scans)}/{len(work)} Dallas T1 files',flush=True)
    require(len({s['digest'] for s in scans})==len(work),'Image reuse')
    write_json(root/('probe.json' if mode=='probe' else 'inventory.json'),
               dict(release=DOI,tree=COMMIT,scans=scans,meta=HASHES,measures=sheets))
    print(f'Checked {len(scans)} T1 scans, {sum(s["size"] for s in scans):,} bytes.',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--mode',choices=('probe','all'),default='probe')
    args = parser.parse_args()
    acquire(args.root,args.mode)
