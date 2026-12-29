"""WHV-Q1 external quality test set. Verify lock before fetching Copenhagen data."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re

from cortex.study.cache import private, write_json
from cortex.study.harmony_fetch import fetch, checksum
from cortex.study.mind_fetch import read_blob
from cortex.study.motion_fetch import items
from cortex.study.overlap import read
from cortex.study.prepare import require
from cortex.study.quality_fit import verify

VERSION = '1.3.0'
DOI = 'doi:10.18112/openneuro.ds004332.v1.3.0'
RAW = f'https://raw.githubusercontent.com/OpenNeuroDatasets/ds004332/{VERSION}/'
TREE = f'https://api.github.com/repos/OpenNeuroDatasets/ds004332/git/trees/{VERSION}?recursive=1'
S3 = 'https://s3.amazonaws.com/openneuro.org/ds004332/'
COMMIT = 'b1515892606534e1711424de0d0cb91f37c7ae39'
RATINGS = 'derivatives/observer_scores/acq-mprage_T1w.tsv'
SCHEMA = RATINGS[:-3]+'json'
NAME = r'(sub-[A-Za-z0-9]+)/anat/\1_(acq-mpragepmcoff_rec-wore_run-0[123]_T1w)\.nii'
HASHES = {
    'README':'786e6ebfa0b3a232f98b05643c54af6bf015fd6bb1dd357a2f7cce3532979a89',
    'dataset_description.json':'e6c40cf39fb51bb8f7bc71ff30eb5c5f4aa88ca4e81da8d2f5134c360f71dc27',
    'participants.json':'7e111d0b9c5a73ab0d000ba18b795217ae79e471ffdcd1945e505c53f2358da9',
    'participants.tsv':'4b7f04a707fb09405eeaa42791f4746d84e69abebdf70acea64c5e48e73ff599',
    'schema.json':'80ae337244225c3b271278d724b871699e4984f957ff9f035c17f78c84ba2fde'
}


def metadata(root):
    for name,sha in HASHES.items():
        require(checksum(root/name)==sha,'Pinned metadata changed')
    desc = read(root/'dataset_description.json')
    require(desc['License']=='CC0' and desc['DatasetDOI']==DOI,'Check release terms')
    tree = read(root/'tree.json')
    require(not tree['truncated'] and tree['sha']==COMMIT,'Unverified release tree')
    entries = {e['path']:e for e in tree['tree']}
    require(entries[RATINGS]['sha']=='91a61b0e6b37f2ae07a7b49b43a4e1ca71df0468',
            'Observer score release changed')
    table = items(root/'participants.tsv','participant_id')
    sequences = read(root/'schema.json')['sequence']['Levels']
    rows = []
    for path in sorted(entries):
        match = re.fullmatch(NAME,path)
        if match is None:
            continue
        who, seq = match.groups()
        require(who in table and seq in sequences and entries[path]['mode']=='120000',
                'Unverified run or participant')
        rows.append(dict(participant=who,sequence=seq,condition=seq[-10:-4],path=path))
    require(len(table)==22 and len(rows)==66 and
            len({(q['participant'],q['sequence']) for q in rows})==66,'Missing scan')
    return rows,entries


def acquire(base):
    verify(base)
    root = base/'prospective-motion'
    private(root)
    for name in HASHES:
        fetch(RAW+(name if name!='schema.json' else SCHEMA),root/name,500000)
    fetch(TREE,root/'tree.json',5000000)
    rows,entries = metadata(root)
    read_blob(fetch(RAW+RATINGS,root/'judgments.tsv',500000),entries[RATINGS])
    for name in ('pointers','images'):
        private(root/name)

    def transfer(pair):
        i,r = pair
        path = r['path']
        ref = fetch(RAW+path,root/'pointers'/f'{i:03}.txt',2048)
        target = read_blob(ref,entries[path]).decode().strip().split('/')[-1]
        match = re.fullmatch(r'(MD5E|SHA256E)-s(\d+)--([0-9a-f]{32,64})\.nii',target)
        require(match is not None,'Unrecognized annex pointer')
        size = int(match[2])
        require(2000000<size<180000000,'Unrecognized uncompressed volume size')
        data = fetch(S3+path,root/'images'/f'{i:03}.nii',size)
        require(data.stat().st_size==size,'Image length mismatch')
        with data.open('rb') as stream:
            actual = hashlib.file_digest(stream,dict(MD5E='md5',SHA256E='sha256')[match[1]]).hexdigest()
        require(actual==match[3],'Copenhagen checksum mismatch')
        return dict(**r,file=data.name,digest=checksum(data),size=size,provider=match[1])

    scans = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for item in pool.map(transfer,enumerate(rows)):
            scans.append(item)
            if len(scans)%6==0:
                print(f'Transfer test · {len(scans)}/66 volumes verified',flush=True)
    require(len({v['digest'] for v in scans})==66,'Duplicate data')
    write_json(root/'inventory.json',dict(release=DOI,tree=COMMIT,scans=scans,meta=HASHES,
               ratings=checksum(root/'judgments.tsv'),lock=checksum(base/'quality/lock.json')))
    print(f'Checked {len(scans)} objects, {sum(q["size"] for q in scans):,} bytes.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    acquire(parser.parse_args().root)
