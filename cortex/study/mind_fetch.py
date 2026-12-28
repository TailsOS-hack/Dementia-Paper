"""WHV-M2. Pinned structural scans for a descriptive MCI/CN study at Michigan.

Never fetch a DAT, unclassified, behavioral or second-session record. Use only
the published release and public checksums. All original metadata stay private.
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

from cortex.study.cache import private, write_json
from cortex.study.harmony_fetch import fetch, checksum
from cortex.study.prepare import require

VER = '1.0.4'
DOI = 'doi:10.18112/openneuro.ds007857.v1.0.4'
RAW = f'https://raw.githubusercontent.com/OpenNeuroDatasets/ds007857/{VER}/'
TREE = f'https://api.github.com/repos/OpenNeuroDatasets/ds007857/git/trees/{VER}?recursive=1'
S3 = 'https://s3.amazonaws.com/openneuro.org/ds007857/'
COMMIT = '286c0ab6f1d9cce3277ff1a2c362a298b01d82f9'
PATTERN = r'(sub-[a-zA-Z0-9]+)/ses-placebo/anat/\1_ses-placebo_T1w.nii.gz'
HASHES = {
    'README': 'ff54ad5457cc15ff04db91662c0a34db4499376478f5fc92dccb2e687e48816e',
    'dataset_description.json': '53eed134a7cf62978042be208ec6c05812af675c022290d491a80b131845dda3',
    'participants.json': 'cba221ee597d56fd2d658b84528b475640336f6c3f6af8e08da743631a63e90c',
    'participants.tsv': 'af05e8a8e392cb122bd141cffe517a598d07a8b70c81d511880060c7bd92e42c'
}
POST = 'UHP_post_upgrade'
PRE = 'MR750_pre_upgrade'
GROUPS = ('MCI','CN')
KEEP = ('group','age','sex','race','ethnicity','education_years','scanner_upgrade')


def select(people, paths):
    table = {row['participant_id']:row for row in people}
    require(len(people) == len(table), 'Repeated participant')
    chosen = []
    included = set()
    for path in sorted(paths):
        match = re.fullmatch(PATTERN,path)
        if not match:
            continue
        key = match[1]
        require(key in table, 'Participant absent from release')
        if table[key]['group'] not in GROUPS:
            continue
        require(key not in included, 'Repeated structural session')
        chosen.append(path)
        included.add(key)
    return table, chosen


def metadata(root):
    for name, sha in HASHES.items():
        require(checksum(root/name) == sha, 'Pinned metadata changed')
    data = json.loads((root/'dataset_description.json').read_text())
    require(data['DatasetDOI'] == DOI and data['License'] == 'CC0', 'Release terms changed')
    tree = json.loads((root/'tree.json').read_text())
    require(tree['sha'] == COMMIT and not tree['truncated'], 'Release tree changed')
    entries = {r['path']:r for r in tree['tree']}
    with (root/'participants.tsv').open() as f:
        people = list(csv.DictReader(f,delimiter='\t'))
    table, chosen = select(people,entries)
    require(len(entries)==len(tree['tree']) and len(table)==302 and len(chosen)==282,
            'Unexpected participant inventory')
    count = Counter()
    for path in chosen:
        person = table[path.split('/')[0]]
        count[person['group'],person['scanner_upgrade']] += 1
        require(person['age_category']=='older' and person['sex'] in ('F','M') and
                (person['age']=='89+' or 65<=float(person['age'])<=89),
                'Review age coding and demographics')
        require(entries[path]['mode']=='120000' and entries[path[:-7]+'.json']['mode']=='100644',
                'Missing annex pointer or sidecar')
    require(count=={('CN',POST):158,('CN',PRE):74,('MCI',POST):49,('MCI','n/a'):1},
            'Scanner version table mismatch')
    return table,chosen,entries


def read_blob(path, entry):
    data = path.read_bytes()
    require(len(data)==entry['size'], 'Release metadata size mismatch')
    prefix = f'blob {len(data)}\0'.encode()
    require(hashlib.sha1(prefix+data).hexdigest()==entry['sha'], 'Release metadata changed')
    return data


def transfer(root,i,path,entries):
    side = path[:-7]+'.json'
    sidecar = fetch(RAW+side,root/'sidecars'/f'{i:03}.json',4096)
    tags = json.loads(read_blob(sidecar,entries[side]))
    for key in ('PatientName','PatientID','PatientBirthDate','PatientAddress','PatientTelephoneNumbers'):
        require(not tags.get(key), 'Potentially identifying sidecar field. Stop for review.')
    ref = fetch(RAW+path,root/'pointers'/f'{i:03}.txt',2048)
    annex = read_blob(ref,entries[path]).decode().strip().split('/')[-1]
    tag = re.fullmatch(r'(MD5E|SHA256E)-s([0-9]+)--([0-9a-f]{32,64})\.nii\.gz',annex)
    require(tag is not None, 'Review published checksum type')
    size = int(tag[2])
    require(400000<=size<=110000000, 'Unexpected acquisition size')
    image = fetch(S3+path,root/'images'/f'{i:03}.nii.gz',size)
    require(image.stat().st_size==size, 'Image size mismatch')
    with image.open('rb') as stream:
        actual = hashlib.file_digest(stream,dict(MD5E='md5',SHA256E='sha256')[tag[1]]).hexdigest()
    require(actual==tag[3], 'Published checksum failed')
    return dict(file=image.name,digest=checksum(image),participant=path.split('/')[0],
                provider=tag[1],size=size,sidecar=checksum(sidecar))


def acquire(root,probe=False):
    private(root)
    for key in HASHES:
        fetch(RAW+key,root/key,250000)
    fetch(TREE,root/'tree.json',16000000)
    table,paths,entries = metadata(root)
    for folder in ('images','sidecars','pointers'):
        private(root/folder)
    work = list(enumerate(paths))
    if probe:
        # A control from each scanner period. Review technical metadata only.
        work = [next((i,p) for i,p in work if table[p.split('/')[0]]['group']=='CN' and
                     table[p.split('/')[0]]['scanner_upgrade']==v) for v in (PRE,POST)]
    scans = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(lambda x:transfer(root,*x,entries),work):
            scans.append(row)
            if len(scans)%10==0:
                print(f'Verified {len(scans)}/{len(work)} MiND T1 files',flush=True)
    require(len({s['digest'] for s in scans})==len(work),'Duplicate image')
    write_json(root/('probe.json' if probe else 'inventory.json'),
               dict(release=DOI,tree=COMMIT,scans=scans,meta=HASHES))
    print(f'Checked {len(scans)} T1 scans, {sum(s["size"] for s in scans):,} bytes.',flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--probe',action='store_true')
    args = cli.parse_args()
    acquire(args.root,args.probe)
