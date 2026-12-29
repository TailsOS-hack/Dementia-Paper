"""WHV-D1 integrity and exact overlap check, before any Dallas predictions."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import nibabel as nib
import numpy as np

from cortex.study import dallas_fetch as source, overlap, quality_holdout, quality_fit as q
from cortex.study.cache import private,write_json
from cortex.study.mind_fetch import read_blob
from cortex.study.overlap import read
from cortex.study.prepare import require,digest


def earlier(root):
    motion=quality_holdout.audit(root)
    meta=read(root/'quality/summary.json')
    data=root/'quality/transport.json'
    require(meta['n']==1308 and meta['method']['transfer']==digest(data) and
            meta['method']['release']==digest(root/'prospective-motion/inventory.json'),
            'Previous technical study changed')
    transport=read(data)
    require(len(transport)==66,'Missing quality transfer images')
    return [*q.prior(root),q.fingerprints(motion),q.fingerprints(transport)]


def verify_series(folder,row,i,path,entries):
    name=f'{i:04}.nii.gz'
    require(row['file']==name,'Unexpected scan name')
    side=folder/'sidecars'/f'{i:04}.json'
    header=json.loads(read_blob(side,entries[path[:-7]+'.json']))
    require(digest(side)==row['sidecar'] and header.get('Manufacturer')=='Philips',
            'Sidecar changed or unexpected scanner')
    image=folder/'images'/name
    pointer=folder/'pointers'/(name+'.txt')
    raw=read_blob(pointer,entries[path]).decode().strip().split('/')[-1]
    match=re.fullmatch(r'(MD5E|SHA256E)-s([0-9]+)--([0-9a-f]{32,64})\.nii\.gz',raw)
    require(match and match[1]==row['provider'] and int(match[2])==row['size'] and
            image.stat().st_size==row['size'] and not image.is_symlink(),'Invalid scan or reference')
    with image.open('rb') as stream:
        check=hashlib.file_digest(stream,{'MD5E':'md5','SHA256E':'sha256'}[match[1]]).hexdigest()
    require(check==match[3] and digest(image)==row['digest'],'Source content changed')
    im=nib.load(image)
    require(im.ndim==3 and im.header.get_xyzt_units()[0]=='mm','Unsupported scan units')
    # Only the affine and intensity array enter the analytic path. Free-text
    # header and DICOM conversion fields are never copied or logged.
    axes=bool(int(im.header['qform_code']) and int(im.header['sform_code']) and
              np.allclose(im.get_qform(),im.get_sform(),atol=.02))
    return dict(file=name,digest=row['digest'],pixel=overlap.pixel(image),axes=axes,
                planes=int(im.shape[-1]))


def manifest(root):
    folder=root/'dallas'
    _,pairs,entries=source.metadata(folder)
    inv=read(folder/'inventory.json')
    require(inv['release']==source.DOI and inv['tree']==source.COMMIT and inv['meta']==source.HASHES,
            'Incorrect cohort')
    for (key,_),r in zip(pairs,inv['scans'],strict=True):
        require(key==(r['participant'],r['wave']),'Visit mismatch')
    return inv['scans'],pairs,entries


def validate(root,record):
    folder=root/'dallas'
    require(record['inventory']==digest(folder/'inventory.json') and record['method']==digest(Path(__file__))
            and record['source']==digest(Path(source.__file__)) and
            record['canonical']==digest(Path(overlap.__file__)),'Inventory or method changed')
    rows,_,_=manifest(root)
    scans=record['scans']
    for i,(s,r) in enumerate(zip(scans,rows,strict=True)):
        require(s['file']==r['file']==f'{i:04}.nii.gz' and s['digest']==r['digest'],'Audit linkage failed')
    require(overlap.guard([*earlier(root),q.fingerprints(scans)])==record['n']==2265,
            'Incomplete screen')
    return scans


def audit(root):
    folder=root/'dallas'
    private(folder)
    rows,pairs,entries=manifest(root)
    scans=[]
    for i,(r,(_,path)) in enumerate(zip(rows,pairs,strict=True)):
        scans.append(verify_series(folder,r,i,path,entries))
        if (i+1)%40==0:
            print(f'Verified file and pixels · {i+1}/{len(rows)}',flush=True)
    record=dict(inventory=digest(folder/'inventory.json'),method=digest(Path(__file__)),
                source=digest(Path(source.__file__)),canonical=digest(Path(overlap.__file__)),
                n=1308+sum(source.COUNTS.values()),scans=scans)
    validate(root,record)
    target=folder/'audit.json'
    if target.exists():
        require(read(target)==record,'Source record changed')
    else:
        write_json(target,record)
    print(f"Checked {record['n']} authorized images. Dallas coordinate checks",
          dict(Counter(r['axes'] for r in scans)),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    audit(cli.parse_args().root)
