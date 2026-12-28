"""Private deterministic duplicate check. Does not certify independent people.

Check exact SHA-256 digests of source files and canonical float32 pixel arrays.
Keep a complete audit outside Git. No held-out binary cohort may be read.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from cortex.study.cache import private, write_json
from cortex.study.mci import candidates
from cortex.study.prepare import require, digest


def read(p):
    return json.loads(p.read_text())


def pixel(path):
    image = nib.as_closest_canonical(nib.load(path))
    array = np.ascontiguousarray(image.get_fdata(dtype=np.float32).T)
    require(array.ndim==3 and np.isfinite(array).all(), 'Unexpected clinical volume')
    return hashlib.sha256(array).hexdigest()


def scan_files(directory, expected):
    inventory = read(directory/'inventory.json')['scans']
    require(len(inventory)==expected, 'Incomplete release')
    for row in inventory:
        filename = row['file']
        require(Path(filename).name==filename, 'Invalid release filename')
        file = directory/'images'/filename
        require(not file.is_symlink() and digest(file)==row['digest'], 'Unverified T1')
        yield row['digest'],pixel(file)


def guard(parts):
    files, content = set(), set()
    for block, count in parts:
        n = 0
        for raw, canonical in block:
            require(raw not in files and canonical not in content,'Overlapping file or exact pixels')
            files.add(raw)
            content.add(canonical)
            n += 1
        require(n==count,'Incomplete duplicate screen')
    return len(files)


def audit(root, source, out, prior=False):
    private(out)
    basis = out/'basis.json'
    keys = ['tensors/index.json','mci/index.json','harmony/inventory.json','aging/inventory.json']
    inputs = {k:digest(root/k) for k in keys}
    method = digest(Path(__file__))
    if not basis.exists():
        development = read(root/keys[0])['participants']
        require(all(r['split'] in ('train','val') for r in development), 'Invalid split')
        items = [[(r['sha256'],r['pixel']) for r in development]]
        items.append([(sha,pixel(path)) for _,path,sha in candidates(source)])
        require([r[0] for r in items[-1]]==[v['sha256'] for v in read(root/keys[1])['scans']],
                'MCI source changed')
        for label, n in (('harmony',165),('aging',301)):
            values = []
            for i,item in enumerate(scan_files(root/label,n)):
                values.append(item)
                if (i+1)%25==0:
                    print(f'Content screening · {label} · {i+1}/{n}',flush=True)
            items.append(values)
        guard(zip(items,[43,15,165,301],strict=True))
        write_json(basis,dict(method=method,inputs=inputs,entries=items))
    record = read(basis)
    require(record['method']==method and record['inputs']==inputs,'Duplicate screen changed')
    items = record['entries']
    n = guard(zip(items,[43,15,165,301],strict=True))
    if prior:
        print(f'Prior authorized scans checked: {n}.')
        return
    matches = []
    for i,item in enumerate(scan_files(root/'mind',282)):
        matches.append(item)
        if (i+1)%25==0:
            print(f'Content screening · Michigan · {i+1}/282',flush=True)
    total = guard(zip([*items,matches],[43,15,165,301,282],strict=True))
    write_json(out/'complete.json',dict(basis=digest(basis),release=digest(root/'mind/inventory.json'),
               method=method,records=matches,checked=total))
    print(f'Full content screen complete on {total} authorized acquisitions.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('root','source','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--prior', action='store_true')
    args=parser.parse_args()
    audit(args.root,args.source,args.out,args.prior)
