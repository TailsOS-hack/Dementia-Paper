"""Lossless G1 label-field capture and verified replay in the T1 age study only.

The original entry points, input files, fitted models and decision rules stay fixed.
Calls with changed geometry, array, model, version or label state fail closed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
import scipy

from cortex import anatomy,geometry,scan
from cortex.study import norm_score,norm_audit,norm_seal,prepare,transfer_challenge
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest


SOURCES={'temple':114,'hongkong':50}
FOLDER='age-replay'


def check(value,why):
    # Scan-level quality rejections can be ValueErrors. Storage errors never are.
    if not value:
        raise RuntimeError(why)


def key(data,spacing):
    check(isinstance(data,np.ndarray) and data.dtype==np.uint8 and data.ndim==3 and
          min(data.shape)>1 and float(spacing)==1.,'Expected the original 1 mm byte array')
    h=hashlib.sha256(b'G1-1mm-array-v1')
    h.update(np.asarray(data.shape,dtype='<u8').tobytes())
    h.update(np.ascontiguousarray(data))
    return h.hexdigest()


def versions(root):
    source=digest(anatomy.MODEL)
    check(source==anatomy.MODEL_DIGEST,'Anatomy model changed')
    return dict(code={m.__name__:digest(Path(m.__file__)) for m in
                      (anatomy,geometry,scan,prepare,norm_score,norm_audit,norm_seal,transfer_challenge)},
                wrapper=digest(Path(__file__)),atlas=source,spacing=1.,
                runtime=[ort.__version__,np.__version__,scipy.__version__],
                audit=digest(root/'norm/audit.json'),g1=digest(root/'g1/lock.json'),
                transfer=digest(root/'transfer/lock.json'))


def validate_labels(labels,shape):
    check(isinstance(labels,np.ndarray) and labels.shape==tuple(shape) and labels.dtype==np.uint8
          and labels.any() and set(np.flatnonzero(np.bincount(labels.ravel())))<=set(anatomy.LABELS),
          'Invalid segmentation content')


def pinned(path,value):
    check(not path.is_symlink() and not path.with_suffix('.next').is_symlink(),'Invalid record path')
    if not path.exists():
        write_json(path,value)
    check(read(path)==value,'Previous result changed')


def safe_read(path):
    check(path.is_file() and not path.is_symlink() and path.stat().st_size<200_000,
          'Unrecognized label-field receipt')
    try:
        return read(path)
    except (OSError,ValueError) as e:
        raise RuntimeError('Invalid label-field receipt') from e


def plan(items):
    ids=sorted(items)
    check(len(set(ids))==len(ids) and all(re.fullmatch(r'[a-f0-9]{64}',i) for i in ids),
          'Invalid input keys')
    return set(ids[::10])


def load(path,entry):
    check(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<150_000_000 and
          digest(path)==entry['labels'],'Missing or changed anatomy array')
    try:
        with path.open('rb') as f:
            v=np.load(f,allow_pickle=False)
            check(f.read(1)==b'','Trailing data in anatomy array')
    except (ValueError,OSError,EOFError) as e:
        raise RuntimeError('Could not read saved anatomy') from e
    validate_labels(v,entry['shape'])
    return v


def encode_error(error):
    return hashlib.sha256(str(error).encode()).hexdigest()


def save_labels(target,labels):
    pending=target.with_suffix('.pending')
    check(not target.is_symlink() and not pending.is_symlink(),'Unexpected segmentation link')
    with pending.open('wb') as f:
        np.save(f,labels,allow_pickle=False)
    if target.exists():
        check(digest(pending)==digest(target),'Segmentation changed at restart')
    pending.replace(target)
    return digest(target)


class Store:
    def __init__(self,folder,manifest=None):
        check(not folder.is_symlink() and folder.is_dir(),'Invalid replay directory')
        self.folder=folder
        self.manifest=manifest
        self.review=set() if manifest is None else plan(manifest)
        self.records={}

    def capture(self,image,spacing):
        k=key(image,spacing)
        check(self.manifest is None and k not in self.records,'Unexpected capture')
        row=dict(input=k,shape=list(image.shape),labels=None,description=None,rejection=None)
        path=self.folder/(k+'.npy')
        stamp=self.folder/(k+'.json')
        try:
            labels,names,desc=anatomy.segment(image,spacing)
        except ValueError as e:
            check(not path.exists(),'Earlier successful segmentation now rejected')
            row.update(rejection=encode_error(e))
            pinned(stamp,row)
            self.records[k]='failed'
            raise
        validate_labels(labels,image.shape)
        check(names==anatomy.LABELS and isinstance(desc,str) and desc,'Missing anatomy definition')
        if stamp.exists():
            prior=safe_read(stamp)
            check(prior['input']==k and prior['shape']==row['shape'] and prior['description']==desc and
                  np.array_equal(load(path,prior),labels),'Recomputed anatomy disagrees with receipt')
        else:
            row.update(labels=save_labels(path,labels),description=desc)
            pinned(stamp,row)
        self.records[k]='captured'
        return labels,names,desc

    def replay(self,image,spacing):
        k=key(image,spacing)
        check(self.manifest is not None and k in self.manifest and k not in self.records,
              'Age study input missing, repeated or changed')
        stamp=self.folder/(k+'.json')
        check(not stamp.is_symlink() and digest(stamp)==self.manifest[k],'Altered label-field receipt')
        entry=safe_read(stamp)
        check(entry['input']==k and entry['shape']==list(image.shape),'Wrong saved array dimensions')
        f=self.folder/(k+'.npy')
        expected=entry.get('rejection')
        if expected is not None:
            check(not f.exists() and entry['labels'] is None,'Unexpected labels on failed input')
            try:
                anatomy.segment(image,spacing)
            except ValueError as e:
                check(encode_error(e)==expected,'Different reason for rejection')
                self.records[k]='failed'
                raise
            raise RuntimeError('Different outcome of failed segmentation')
        saved=load(f,entry)
        desc=entry['description']
        check(isinstance(desc,str) and desc,'Invalid label definition')
        if k in self.review:
            try:
                labels,names,method=anatomy.segment(image,spacing)
            except ValueError as e:
                raise RuntimeError('Fresh segmentation failed') from e
            validate_labels(labels,image.shape)
            check(np.array_equal(saved,labels) and method==desc and names==anatomy.LABELS,
                  'Fresh segmentation differs from stored output')
            self.records[k]='recomputed'
        else:
            self.records[k]='reused'
        return saved,anatomy.LABELS.copy(),desc


@contextmanager
def calls(store):
    """Install only for the duration of one serial G1 or T1 age invocation."""
    check(scan.segment is anatomy.segment,'Study process already has a custom segmenter')
    original=scan.segment
    scan.segment=store.capture if store.manifest is None else store.replay
    try:
        yield
    finally:
        scan.segment=original


def inventory(folder):
    found={}
    for stamp in sorted(folder.glob('*.json')):
        k=stamp.stem
        check(re.fullmatch('[0-9a-f]{64}',k) and k not in found,'Unexpected anatomy record')
        entry=safe_read(stamp)
        check(entry['input']==k,'Stored input key changed')
        path=stamp.with_suffix('.npy')
        if entry['rejection'] is None:
            load(path,entry)
        else:
            check(not path.exists() and entry['labels'] is None,'Unexpected anatomy file')
        found[k]=digest(stamp)
    check({f.stem for f in folder.glob('*.npy')}<=set(found),'Unverified anatomy file')
    return found


def g1_records(root,name):
    lock=digest(root/'g1/lock.json')
    rows=norm_score.collect(root,name,lock)
    check(len(rows)==SOURCES[name],'Unexpected age transfer roster')
    return [digest(root/'g1'/name/f'{i:03}.json') for i in range(len(rows))]


def capture(root,name):
    check(name in SOURCES,'Only technical age cohorts are permitted')
    folder=root/FOLDER/name
    private(folder)
    fields=folder/'fields'
    private(fields)
    state=versions(root)
    spec=dict(cohort=name,method=state)
    start=folder/'method.json'
    existing=list((root/'g1'/name).glob('*.json'))
    check(start.exists() or not existing,'G1 age scores predate this capture')
    pinned(start,spec)
    store=Store(fields)
    with calls(store):
        norm_score.score(root,[name])
    inputs=g1_records(root,name)
    manifest=inventory(fields)
    check(versions(root)==state and 0<len(manifest)<=len(inputs),'Unexpected capture count')
    pinned(folder/'manifest.json',dict(spec=spec,fields=manifest,original=inputs))
    pinned(folder/'manifest-proof.json',dict(digest=digest(folder/'manifest.json')))
    print('G1',name,'verified field records',len(manifest),'of',len(inputs),flush=True)


def replay(root,name,weights):
    check(name in SOURCES and weights is not None,'Only T1 age challenges are permitted')
    folder=root/FOLDER/name
    fields=folder/'fields'
    state=versions(root)
    spec=dict(cohort=name,method=state)
    source=folder/'manifest.json'
    check(safe_read(folder/'manifest-proof.json')==dict(digest=digest(source)),'Changed archive manifest')
    manifest=safe_read(source)
    entries=inventory(fields)
    check(manifest==dict(spec=spec,fields=entries,original=g1_records(root,name)) and
          safe_read(folder/'method.json')==spec,'Invalid anatomical linkage')
    tgt=folder/'checks'
    private(tgt)
    proof=folder/'replay.json'
    active=folder/'replay-method.json'
    existing=list((root/'transfer'/name).glob('[0-9][0-9][0-9].json'))
    check(active.exists() or not existing,'Age challenge predates this replay')
    pinned(active,dict(source=digest(source),spec=spec))
    store=Store(fields,entries)
    # Record the path taken for every segmenter call before the downstream score is written.
    invoke=store.replay
    def audited(image,spacing):
        try:
            return invoke(image,spacing)
        finally:
            k=key(image,spacing)
            if k in store.records:
                pinned(tgt/(k+'.json'),dict(key=k,mode=store.records[k],receipt=entries[k]))
    store.replay=audited
    with calls(store):
        rows=transfer_challenge.process(root,name,weights)
    check(len(rows)==SOURCES[name] and {f.stem for f in tgt.glob('*.json')}==set(entries)
          and versions(root)==state and inventory(fields)==entries,'Incomplete challenge replay')
    summary=dict(recomputed=0,reused=0,failed=0)
    for k in entries:
        obj=safe_read(tgt/(k+'.json'))
        failed=safe_read(fields/(k+'.json'))['rejection'] is not None
        mode='failed' if failed else 'recomputed' if k in store.review else 'reused'
        check(obj==dict(key=k,mode=mode,receipt=entries[k]),'Wrong replay path')
        summary[mode]+=1
    pinned(proof,dict(link=digest(source),challenge=digest(root/'transfer'/name/'index.json'),
                      counts=summary,eligible=len(rows)))
    print('T1',name,'age replay',summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('operation',choices=('capture','replay'))
    p.add_argument('sources',nargs='+',choices=tuple(SOURCES))
    p.add_argument('--weights',type=Path)
    args=p.parse_args()
    for group in args.sources:
        if args.operation=='capture':
            capture(args.root,group)
        else:
            replay(args.root,group,args.weights)
