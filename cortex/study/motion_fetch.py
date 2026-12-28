"""Public CC0 MR-ART v1.0.2. Acquire 436 T1 images with paired ratings locally."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re

from cortex.study.cache import private, write_json
from cortex.study.harmony_fetch import fetch, checksum
from cortex.study.mind_fetch import read_blob
from cortex.study.prepare import require

VERSION = '1.0.2'
DOI = 'doi:10.18112/openneuro.ds004173.v1.0.2'
RAW = f'https://raw.githubusercontent.com/OpenNeuroDatasets/ds004173/{VERSION}/'
TREE = f'https://api.github.com/repos/OpenNeuroDatasets/ds004173/git/trees/{VERSION}?recursive=1'
S3 = 'https://s3.amazonaws.com/openneuro.org/ds004173/'
COMMIT = 'fb45b349f21faa4b65ad23089788bbea30d07d74'
CONDITIONS = ('standard','headmotion1','headmotion2')
NAME = r'(sub-[A-Za-z0-9]+)_acq-(standard|headmotion[12])_T1w'
HASHES = {
    'README':'b052ab51192114f1acf5e4026dd8b72b2c5581d3c0efe7985da5d7b4674f7049',
    'dataset_description.json':'e091810cdc27fcf1b64162c22cd0f1f8da2a48e9283d0511e49b3660ab6f2a40',
    'participants.json':'77c97c9cce7481b20ddc7a8f6f60ad0f9ca4de00dfbb5c8728ff2ad75360dc38',
    'participants.tsv':'9f3c245c2a6e3fa8722633faadac3a5b53486acbb1a3819c0b4ac93ebf7cce5a',
    'derivatives/scores.tsv':'d7b824ca20a79f1c0dd868625a49cba1278c81ee6be2beaa92c215b034963207',
    'derivatives/mriqc-0.16.1/group_T1w.tsv':'d4e374a3593b041abbcdc4205f76ddc52f7669c4e455751491f510d63adf6081'
}


def items(path,key):
    with path.open() as f:
        records = list(csv.DictReader(f,delimiter='\t'))
    by_name = {r[key]:r for r in records}
    require(len(by_name)==len(records), 'Duplicate record')
    return by_name


def metadata(root):
    for path,wanted in HASHES.items():
        require(checksum(root/Path(path).name)==wanted,'Published metadata changed')
    desc = json.loads((root/'dataset_description.json').read_text())
    require(desc['License']=='CC0' and desc['DatasetDOI']==DOI,'Review release terms')
    tree = json.loads((root/'tree.json').read_text())
    require(not tree['truncated'] and tree['sha']==COMMIT,'Incomplete tree')
    table = items(root/'participants.tsv','participant_id')
    ratings = items(root/'scores.tsv','bids_name')
    metrics = items(root/'group_T1w.tsv','bids_name')
    entries = {v['path']:v for v in tree['tree'] if v['path'].endswith('_T1w.nii.gz')}
    require(len(table)==148 and len(entries)==len(ratings)==436 and
            set(metrics)==set(ratings),'Unexpected motion roster')
    rows = []
    for name in sorted(ratings):
        match = re.fullmatch(NAME,name)
        require(match is not None and match[1] in table,'Unmatched acquisition')
        person, condition = match.groups()
        grade = int(ratings[name]['score'])
        require(grade in (1,2,3), 'Unrecognized expert rating')
        path = f'{person}/anat/{name}.nii.gz'
        require(entries[path]['mode']=='120000','Missing release checksum')
        rows.append(dict(participant=person,condition=condition,grade=grade,
                         age=float(table[person]['age']),sex=table[person]['sex'],path=path))
    require(Counter(q['condition'] for q in rows)==dict(zip(CONDITIONS,[148,141,147])),
            'Missing motion condition')
    require(Counter(q['grade'] for q in rows)=={1:129,2:109,3:198},'Rating totals changed')
    require(Counter(Counter(q['participant'] for q in rows).values())=={3:140,2:8},
            'Repeated participants not linked')
    return rows, entries


def acquire(root):
    private(root)
    for path in HASHES:
        fetch(RAW+path,root/Path(path).name,1200000)
    fetch(TREE,root/'tree.json',5000000)
    rows,entries = metadata(root)
    for item in ('images','pointers'):
        private(root/item)

    def download(args):
        i,row = args
        path = row['path']
        ref = fetch(RAW+path,root/'pointers'/f'{i:03}.txt',2048)
        target = read_blob(ref,entries[path]).decode().strip().split('/')[-1]
        match = re.fullmatch(r'(MD5E|SHA256E)-s([0-9]+)--([0-9a-f]{32,64})\.nii\.gz',target)
        require(match is not None,'Review source checksum type')
        size = int(match[2])
        require(400000<=size<=110000000,'Unexpected MR-ART object size')
        data = fetch(S3+path,root/'images'/f'{i:03}.nii.gz',size)
        require(data.stat().st_size==size,'Motion file size mismatch')
        with data.open('rb') as f:
            actual = hashlib.file_digest(f,dict(MD5E='md5',SHA256E='sha256')[match[1]]).hexdigest()
        require(actual==match[3],'Motion source checksum mismatch')
        return dict(file=data.name,digest=checksum(data),size=size,provider=match[1],
                    participant=row['participant'],condition=row['condition'])

    scans = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for item in pool.map(download,enumerate(rows)):
            scans.append(item)
            if len(scans)%20==0:
                print(f'MR-ART · {len(scans)}/436 objects verified',flush=True)
    require(len({q['digest'] for q in scans})==436,'Repeated image content')
    write_json(root/'inventory.json',dict(release=DOI,tree=COMMIT,scans=scans,meta=HASHES))
    print(f'Checked {len(scans)} objects, {sum(q["size"] for q in scans):,} bytes.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    acquire(parser.parse_args().root)
