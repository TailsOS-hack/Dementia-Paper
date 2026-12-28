"""Fetch only the CC0 ON-Harmony T1w sessions and their demographic dictionary.

Reference: Warrington et al., Scientific Data 12, 609 (2025).
No study inputs leave the machine. The only requests are for public OpenNeuro
objects. Changing the release requires a separate review and new directory.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

RELEASE = '2.0.1'
DOI = 'doi:10.18112/openneuro.ds004712.v2.0.1'
RAW = f'https://raw.githubusercontent.com/OpenNeuroDatasets/ds004712/{RELEASE}/'
TREE = f'https://api.github.com/repos/OpenNeuroDatasets/ds004712/git/trees/{RELEASE}?recursive=1'
S3 = 'https://s3.amazonaws.com/openneuro.org/ds004712/'
PATTERN = r'(sub-[0-9]+)/(ses-[A-Za-z0-9]+)/anat/\1_\2_T1w.nii.gz'


def fetch(url, dest, limit, expected=None):
    if not dest.is_file():
        tmp = dest.with_suffix(dest.suffix+'.partial')
        proc = subprocess.run(['curl','--disable','--fail','--silent','--proto','=https',
                               '--connect-timeout','20','--max-time','180','--retry','3',
                               '--max-filesize',str(limit),'--output',str(tmp),url],
                              stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if proc.returncode:
            raise RuntimeError(f'Public release request failed (curl {proc.returncode}).')
        if expected and (tmp.stat().st_size != limit or checksum(tmp)!=expected):
            raise ValueError('Size or SHA-256 mismatch. Quarantined partial object.')
        tmp.replace(dest)
    if expected and (dest.stat().st_size!=limit or checksum(dest)!=expected):
        raise ValueError('Existing object integrity failure.')
    return dest


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def download(root):
    os.umask(0o077)
    if root.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Store study data outside the source tree.')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    desc=json.loads(fetch(RAW+'dataset_description.json',root/'description.json',100000).read_text())
    if desc['DatasetDOI']!=DOI or desc['License']!='CC0':
        raise ValueError('Review release version and terms.')
    tree=json.loads(fetch(TREE,root/'tree.json',20_000_000).read_text())
    paths=sorted(t['path'] for t in tree['tree'] if t['path'].endswith('_T1w.nii.gz'))
    if tree['truncated'] or len(paths)!=165 or any(not re.fullmatch(PATTERN,p) for p in paths):
        raise ValueError('Unexpected publication layout.')
    for file in ('README','participants.tsv','participants.json'):
        fetch(RAW+file,root/file,100000)
    with (root/'participants.tsv').open() as f:
        table=list(csv.DictReader(f,delimiter='\t'))
    if len(table)!=20 or {r['participant_id'] for r in table}!={p.split('/')[0] for p in paths}:
        raise ValueError('Participant crosswalk does not match the released session inventory.')
    paths=sorted(paths,key=lambda p:(p.split('/')[1][-3:]!='001',p.split('/')[1],p))
    files=root/'images'
    refs=root/'checksums'
    files.mkdir(exist_ok=True)
    refs.mkdir(exist_ok=True)
    def transfer(pair):
        i, p = pair
        link=fetch(RAW+p,refs/f'{i:03}.txt',2000).read_text().strip().split('/')[-1]
        match=re.fullmatch(r'SHA256E-s([0-9]+)--([0-9a-f]{64})\.nii\.gz',link)
        if not match:
            raise ValueError('Unsupported release checksum format.')
        n=int(match[1])
        if not 500000 <= n <= 100000000:
            raise ValueError('Unexpected volume size.')
        out=fetch(S3+p,files/f'{i:03}.nii.gz',n,match[2])
        pid,session=p.split('/')[:2]
        return dict(file=out.name,participant=pid,scanner=session[4:-3],run=int(session[-3:]),
                    digest=match[2],size=n)
    records=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(transfer, enumerate(paths)):
            records.append(row)
            if len(records)%5==0:
                print(f'{len(records)}/165 T1 files verified against release SHA-256',flush=True)
    if len({r['digest'] for r in records})!=165:
        raise ValueError('Duplicate images in release.')
    obj=dict(release=DOI,tree=tree['sha'],scans=records,participants=checksum(root/'participants.tsv'))
    (root/'inventory.json').write_text(json.dumps(obj,indent=2)+'\n')
    print(f'Complete. {len(table)} volunteers. {sum(r["size"] for r in records):,} verified bytes.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    download(cli.parse_args().directory)
