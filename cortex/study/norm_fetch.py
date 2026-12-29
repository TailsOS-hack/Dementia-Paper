"""WHV-G1. Pin three public adult structural MRI releases, no task or diffusion data.

Basel supplies anatomical reference slopes. Philadelphia and Hong Kong are
two separate transport studies. These datasets supply no diagnostic labels.
"""
from __future__ import annotations
import argparse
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

SOURCES = {
    "basel": {
        "code": "ds004711",
        "version": "1.0.0",
        "matrix": "0fa37692c62402d79df734e81469153659803456",
        "roster": 189,
        "scans": 103,
        "fields": [
            "gender"
        ],
        "hashes": {
            "README": "ff08f53647026530325f44271da7ad9a2c829619d63af789ccd608c4ecf5da14",
            "dataset_description.json": "2b04ac7f00ba6954ea94bd65100a48eeedd7db72bade1826143e6363be7bc1a8",
            "participants.json": "aad01b1ed10a6d8967a4aec12b0134806290b6c24318915f5b280a00a1bcbb6a",
            "participants.tsv": "467cd3b07c3b0207f8476210e6c0cbcdb7d6aa16d1f30e1ea186da9fb1f3027b"
        }
    },
    "temple": {
        "code": "ds005123",
        "version": "1.1.3",
        "matrix": "a3213b56b7bd27d7e3ac10577558eb26bb7c2a61",
        "roster": 114,
        "scans": 114,
        "fields": [
            "sex",
            "race",
            "ethnicity"
        ],
        "hashes": {
            "README": "b040645cc716ba3261b6ec7cfcae8333ee7dd6b522905e47df63215344ed28d8",
            "dataset_description.json": "9516ee528aa0a5931cb37d7dbedf5f3a9736a24ed3efe5abfb609dee2c3d1cdc",
            "participants.json": "03f05225d79523ba5bd1b3ec2837fb39a20da6ccd16d836ed79916e19fc8a00e",
            "participants.tsv": "410576ff5a34029088d3bf0ad583d16eea530877911881625df4b4853a1fa643"
        }
    },
    "hongkong": {
        "code": "ds004718",
        "version": "1.1.2",
        "matrix": "97fe5309f910a3f7e97f29eb3532d9ab82b18d59",
        "roster": 52,
        "scans": 50,
        "fields": [
            "sex"
        ],
        "hashes": {
            "README": "3fe01f9c247c3c99e0f2920aee7ef0dcf504376eea47685b6c538df199f9ef54",
            "dataset_description.json": "3f6ebe332a36160ecfd0aa3824c15c1f65074e8f35227f6499cf51855f992393",
            "participants.json": "1976339c7307e77f6619fafe2a24aae2b0858ff88ed8e8ad601426310db4b3a0",
            "participants.tsv": "62ea35b7524797e7735d7ed82aa7bc83d4cf43b51018c5268dd498dc6cbae8fd"
        }
    }
}
T1 = r'(sub-[a-zA-Z0-9]+)/anat/\1_T1w\.nii\.gz'


def select(name, people, paths):
    """Filter by age and available run before any image transfer."""
    src = SOURCES[name]
    table = {p['participant_id']:p for p in people}
    require(len(table)==len(people), 'Repeated participant key')
    seen = set()
    choices = []
    for path in paths:
        match = re.fullmatch(T1,path)
        if not match:
            continue
        pid = match[1]
        require(pid in table and pid not in seen, 'Repeated or unlinked acquisition')
        seen.add(pid)
        p = table[pid]
        age = float(p['age'])
        require(0<age<110, 'Age missing or out of range')
        if name=='basel' and age<40:
            continue
        require(age>=18, 'Unexpected non-adult row')
        fields = {k:p[k] for k in src['fields']}
        require(fields.get('gender',fields.get('sex')) in
                (('female','male') if name=='basel' else ('F','M','O')), 'Unexpected source categories')
        choices.append((path,dict(participant=pid,age=age,**fields)))
    return sorted(choices)


def metadata(folder, name):
    src = SOURCES[name]
    tree = json.loads((folder/'tree.json').read_text())
    require(tree['sha']==src['matrix'] and not tree['truncated'], 'Review release tree')
    entries = {r['path']:r for r in tree['tree']}
    for key,sha in src['hashes'].items():
        require(checksum(folder/key)==sha, 'Release metadata changed')
        read_blob(folder/key,entries[key])
    desc = json.loads((folder/'dataset_description.json').read_text())
    doi = f"doi:10.18112/openneuro.{src['code']}.v{src['version']}"
    require(desc['License']=='CC0' and desc['DatasetDOI']==doi, 'Review terms')
    with (folder/'participants.tsv').open() as stream:
        people = list(csv.DictReader(stream,delimiter='\t'))
    choices = select(name,people,entries)
    require(len(entries)==len(tree['tree']) and len(people)==src['roster'] and
            len(choices)==src['scans'], 'Review release completeness')
    return doi,entries,choices


def parse_pointer(raw):
    match = re.fullmatch(r'(MD5E|SHA256E)-s([0-9]+)--([a-f0-9]{32,64})\.nii\.gz',
                         raw.decode().strip().split('/')[-1])
    require(match is not None and len(match[3])=={'MD5E':32,'SHA256E':64}[match[1]],
            'Unknown release checksum')
    n = int(match[2])
    require(400000<=n<=100000000, 'Questionable size')
    return n,{'MD5E':'md5','SHA256E':'sha256'}[match[1]],match[3]


def verify(file, raw):
    n,algorithm,expected = parse_pointer(raw)
    require(file.stat().st_size==n and not file.is_symlink(), 'Unexpected image')
    with file.open('rb') as f:
        require(hashlib.file_digest(f,algorithm).hexdigest()==expected, 'Image differs from source')
    return dict(file=file.name,size=n,digest=checksum(file),provider=algorithm)


def acquire(root, name, probe):
    src = SOURCES[name]
    code,ver = src['code'],src['version']
    folder = root/name
    private(folder)
    for p in ('images','pointers'):
        private(folder/p)
    raw = f'https://raw.githubusercontent.com/OpenNeuroDatasets/{code}/{ver}/'
    for key in src['hashes']:
        fetch(raw+key,folder/key,300000)
    tree = f'https://api.github.com/repos/OpenNeuroDatasets/{code}/git/trees/{ver}?recursive=1'
    fetch(tree,folder/'tree.json',24000000)
    doi,entries,choices = metadata(folder,name)

    def get(item):
        i,(path,link) = item
        filename = f'{i:03}.nii.gz'
        entry = entries[path]
        require(entry['mode']=='120000', 'Missing release pointer')
        pointer = fetch(raw+path,folder/'pointers'/(filename+'.txt'),2048)
        data = read_blob(pointer,entry)
        limit,_,_ = parse_pointer(data)
        image = fetch(f'https://s3.amazonaws.com/openneuro.org/{code}/'+path,
                      folder/'images'/filename,limit)
        return dict(**verify(image,data),**link)

    scans = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(get,enumerate(choices[:1] if probe else choices)):
            scans.append(result)
            if len(scans)%20==0:
                print(f'{name} · verified {len(scans)}/{len(choices)} T1 images',flush=True)
    require(len({s['digest'] for s in scans})==len(scans), 'Duplicate files')
    record = dict(release=doi,source=src,scans=scans)
    target = folder/('probe.json' if probe else 'inventory.json')
    if target.exists():
        require(json.loads(target.read_text())==record, 'Inventory changed')
    else:
        write_json(target,record)
    print(f"{name} · {len(scans)} scans · {sum(s['size'] for s in scans):,} bytes",flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('sources',choices=tuple(SOURCES),nargs='+')
    cli.add_argument('--probe',action='store_true')
    args = cli.parse_args()
    for source in args.sources:
        acquire(args.root,source,args.probe)
