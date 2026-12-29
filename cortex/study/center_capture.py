"""WHV-L1S. Retain the original geometry for a later source-plane check.

The observer receives only tensors, labels, geometry and technical measurements.
It returns the unmodified output of the earlier preparation routine.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path

import numpy as np

from cortex import geometry,anatomy
from cortex.study import brainlat_prepare as prep
from cortex.study.cache import write_json,private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


SOURCE=prep.describe
PLAN=Path(__file__).resolve().parents[2]/'docs/whole-volume/center-planes.md'
FOLDER='center-labels'


def method(root):
    return dict(plan=digest(PLAN),software=digest(Path(__file__)),preparation=prep.signature(root))


def pixel_hash(label):
    return hashlib.sha256(np.ascontiguousarray(label)).hexdigest()


def location(folder,sig):
    require(prep.release.ident(sig),'Unexpected label key')
    return folder/(sig+'.npz')


def store(path,fields):
    require(not path.is_symlink() and not path.with_suffix('.next').is_symlink(),'Unexpected label link')
    if not path.exists():
        write_json(path,fields)
    require(read(path)==fields,'Prior label record changed')


def geometry_check(label,matrix,record):
    require(tuple(label.shape)==tuple(record['shape']) and label.ndim==3 and
            label.dtype==np.uint8 and label.any() and pixel_hash(label)==record['segmentation'],
            'Displaced or changed anatomy')
    require(set(np.flatnonzero(np.bincount(label.ravel())))<=set(anatomy.LABELS),
            'Unrecognized input label')
    require(matrix.shape==(4,4) and np.isfinite(matrix).all() and
            geometry.verify(matrix).tolist()==record['spacing'],'Source frame changed')
    grid=np.asarray(record['grid'])
    require(np.array_equal(geometry.make_grid(label>0,matrix),grid),'Changed physical support')
    projector=geometry.Projector(label.shape,matrix,grid)
    coverage,axes=prep.support(label,projector)
    require(coverage==record['coverage'] and axes==record['brain_axes'],
            'Inconsistent coverage description')
    return projector


def load(folder,row,receipt=None):
    require(row['accepted'],'No labels for a failed input')
    f=location(folder,row['segmentation'])
    require(not f.is_symlink() and f.stat().st_size<100_000_000,'Unexpected label file')
    stamp=f.with_suffix('.json')
    require(not stamp.is_symlink() and stamp.is_file(),'Missing anatomy receipt')
    data=read(stamp)
    require((receipt is None or data==receipt) and data['key']==row['segmentation']
            and data['file']==digest(f),'Label archive changed')
    with np.load(f,allow_pickle=False) as z:
        require(set(z.files)=={'labels','matrix'},'Unexpected array in anatomy archive')
        label,matrix=z['labels'],z['matrix']
    require(data['frame']==matrix.tolist(),'Coordinates changed')
    projector=geometry_check(label,matrix,row)
    return label,matrix,projector,data


def capture(folder,labels,matrix,description):
    require(description['segmentation']==pixel_hash(labels),'Original label signature failed')
    path=location(folder,description['segmentation'])
    tmp=path.with_suffix('.pending')
    require(not path.is_symlink() and not tmp.is_symlink(),'Unexpected anatomy link')
    if not path.exists():
        require(not path.with_suffix('.json').exists(),'Previous label file disappeared')
        with tmp.open('wb') as f:
            np.savez_compressed(f,labels=labels,matrix=matrix)
        tmp.replace(path)
    data=dict(key=description['segmentation'],file=digest(path),frame=matrix.tolist())
    store(path.with_suffix('.json'),data)
    old,affine,_,_=load(folder,dict(description,accepted=True),data)
    require(np.array_equal(old,labels) and np.array_equal(affine,matrix),'Anatomy mismatch')


@contextmanager
def observer(folder):
    require(prep.describe is SOURCE and not folder.is_symlink(),'Unexpected capture configuration')

    def preserve(x,labels,matrix,grid,coverage,metrics):
        record=SOURCE(x,labels,matrix,grid,coverage,metrics)
        capture(folder,labels,matrix,record)
        return record

    prep.describe=preserve
    try:
        yield
    finally:
        prep.describe=SOURCE


def records(root,items):
    folder=root/FOLDER/'fields'
    accepted=[r for r in items if r['accepted']]
    names={r['segmentation'] for r in accepted}
    require(len(names)==len(accepted)>0 and {f.stem for f in folder.glob('*.npz')}==names==
            {f.stem for f in folder.glob('*.json')},'Unexpected label count or duplicate')
    results=[]
    for r in items:
        if r['accepted']:
            _,_,_,entry=load(folder,r)
            results.append(entry)
        else:
            require('segmentation' not in r,'Rejected input has stored labels')
            results.append(None)
    return results


def prepare(root):
    dest=root/FOLDER
    original=root/prep.INPUT
    private(dest)
    folder=dest/'fields'
    private(folder)
    require(not dest.is_symlink() and not folder.is_symlink(),'Invalid execution location')
    state=method(root)
    start=dest/'method.json'
    require(start.exists() or not list(original.glob('[0-9][0-9][0-9].json')),
            'Cannot attach retrospective labels to another run')
    store(start,state)
    with observer(folder):
        prep.prepare_all(root)
    items=prep.validate(root,verify=False)
    fields=records(root,items)
    require(state==method(root) and len(fields)==prep.SIZE,'Source changed during capture')
    summary=dict(method=state,records=fields,index=digest(original/'index.json'))
    store(dest/'index.json',summary)
    print('Verified source anatomy and coordinates for',sum(v is not None for v in fields),
          'of',len(fields),'development records.')


def verify(root,items):
    src=root/FOLDER
    state=method(root)
    data=read(src/'index.json')
    require(read(src/'method.json')==state==data['method'] and
            data['index']==digest(root/prep.INPUT/'index.json') and
            len(items)==len(data['records'])==prep.SIZE and
            read(root/prep.INPUT/'index.json')['records']==items,'Mismatched source replay')
    for r,item in zip(items,data['records'],strict=True):
        if r['accepted']:
            require(isinstance(item,dict) and item.get('key')==r['segmentation'],
                    'No matching anatomy receipt')
            folder=src/'fields'
            archive=location(folder,item['key'])
            log=archive.with_suffix('.json')
            require(not folder.is_symlink() and not archive.is_symlink() and not log.is_symlink()
                    and archive.is_file() and log.is_file() and read(log)==item
                    and digest(archive)==item['file'],'Archived anatomy changed')
        else:
            require(item is None,'Unexpected anatomy for unsupported input')
    return data['records']


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    prepare(cli.parse_args().root)
