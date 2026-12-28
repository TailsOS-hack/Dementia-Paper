"""WHV-A1. Verify the pinned CC0 aging release. Retrieve one T1 per volunteer."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
from cortex.study.harmony_fetch import fetch,checksum
from cortex.study.prepare import require
from cortex.study.cache import write_json,private

VER='1.0.13'
DOI='doi:10.18112/openneuro.ds003592.v1.0.13'
RAW=f'https://raw.githubusercontent.com/OpenNeuroDatasets/ds003592/{VER}/'
TREE=f'https://api.github.com/repos/OpenNeuroDatasets/ds003592/git/trees/{VER}?recursive=1'
S3='https://s3.amazonaws.com/openneuro.org/ds003592/'
PATTERN=r'(sub-[a-zA-Z0-9]+)/ses-1/anat/\1_ses-1_T1w.nii.gz'
COMMIT='b751b53f4dcc73997bd14a3b07802c0fad8b4192'
HASHES=dict([
    ('participants.tsv','c519fb19176d4fe9cc6665514d48e4efa789d81f49140e0c7adbe2c57f5db28d'),
    ('participants.json','5c7c563457b4639f6405ce7ed6b461c1612eeea327bb5ea877255b13b10a0cca'),
    ('dataset_description.json','e623e6244d3106672abd70ce7443ef2ed4724bd287275823565b244512761e66')
])


def metadata(root):
    for key,expected in HASHES.items():
        require(checksum(root/key)==expected,'Public metadata changed')
    desc=json.loads((root/'dataset_description.json').read_text())
    require(desc['License']=='CC0' and desc['DatasetDOI']==DOI,'Review release terms')
    tree=json.loads((root/'tree.json').read_text())
    require(tree['sha']==COMMIT and not tree['truncated'],'Data tree changed')
    paths=sorted(x['path'] for x in tree['tree'] if x['path'].endswith('_T1w.nii.gz'))
    require(len(paths)==301 and all(re.fullmatch(PATTERN,p) for p in paths),'T1 inventory changed')
    with (root/'participants.tsv').open() as f:
        people=list(csv.DictReader(f,delimiter='\t'))
    table={p['participant_id']:p for p in people}
    require(len(people)==len(table)==301 and set(table)=={q.split('/')[0] for q in paths},
            'Participant linkage error')
    require(Counter((p['site'],p['agegroup']) for p in people)==
            {('1','O'):84,('1','Y'):154,('2','O'):36,('2','Y'):27},'Site or age roster changed')
    require(all(p['sex'] in {'F','M','n/a'} and (p['age']=='89+' or float(p['age'])>0) for p in people),
            'Review recorded categories')
    # Older and younger volunteers remain different strata. No prediction sorting.
    ordered=sorted(paths,key=lambda q:(table[q.split('/')[0]]['agegroup'],q))
    return table,ordered


def acquire(root):
    private(root)
    for file in (*HASHES,'README'):
        fetch(RAW+file,root/file,100000)
    fetch(TREE,root/'tree.json',10_000_000)
    table,paths=metadata(root)
    refs=root/'checksums'
    images=root/'images'
    private(refs)
    private(images)

    def transfer(args):
        i,p=args
        annex=fetch(RAW+p,refs/f'{i:03}.txt',2500).read_text().strip().split('/')[-1]
        tag=re.fullmatch(r'(MD5E|SHA256E)-s([0-9]+)--([0-9a-f]{32,64})\.nii\.gz',annex)
        require(tag is not None,'Unexpected checksum algorithm. Review the provider manifest.')
        n=int(tag[2])
        require(400000<=n<=100000000,'Unexpected release size')
        obj=fetch(S3+p,images/f'{i:03}.nii.gz',n)
        require(obj.stat().st_size==n,'Acquisition size changed')
        # Historical releases include MD5E data-integrity records. Store our own
        # SHA-256 in addition to verifying each published object checksum.
        with obj.open('rb') as f:
            actual=hashlib.file_digest(f,{'MD5E':'md5','SHA256E':'sha256'}[tag[1]]).hexdigest()
        require(actual==tag[3],'Release checksum mismatch')
        person=p.split('/')[0]
        return dict(file=obj.name,digest=checksum(obj),provider=tag[1],participant=person,size=n)

    scans=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(transfer,enumerate(paths)):
            scans.append(row)
            if len(scans)%10==0:
                print(f'{len(scans)}/301 public T1 objects verified',flush=True)
    require(len({s['digest'] for s in scans})==301,'Duplicate image')
    write_json(root/'inventory.json',dict(release=DOI,tree=COMMIT,scans=scans,meta=HASHES))
    print(f'Verified {len(scans)} images, {len(table)} people, {sum(s["size"] for s in scans):,} bytes.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    acquire(cli.parse_args().directory)
