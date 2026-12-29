"""WHV-P6. Generate training-only motion inputs from the 1 mm development source."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
from scipy import fft, ndimage
import torch

from cortex import anatomy, geometry, scan
from cortex.study import fit, paired_views, prepare
from cortex.study.cache import private,write_json
from cortex.study.freeze import verify_lock
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

VERSION='WHV-P6'
# Rotation plane, degrees, translation axis, millimeters, encoding axis, frequency band.
MOTION={
    'turn': ((1,2),1.5,2,1.,1,.025,.115),
    'nod': ((0,1),2.5,0,1.5,2,.040,.210),
}
PLAN=Path(__file__).resolve().parents[2]/'docs/whole-volume/motion-training.md'


class FieldOfView(ValueError):
    """A planned rigid transform would move labeled tissue out of the array."""


def pose(shape,kind,index):
    require(kind in MOTION and isinstance(index,int) and 0<=index<43 and
            len(shape)==3 and min(shape)>1,'Invalid motion specification')
    axes,degrees,direction,distance=MOTION[kind][:4]
    gen=np.random.Generator(np.random.PCG64(931007+1000*list(MOTION).index(kind)+index))
    turn,move=gen.choice([-1,1],size=2)
    a=math.radians(degrees*turn)
    c,s=math.cos(a),math.sin(a)
    rotation=np.eye(3)
    rotation[np.ix_(axes,axes)]=[[c,-s],[s,c]]
    centre=(np.asarray(shape,dtype=float)-1)/2
    shift=np.eye(3)[direction]*(distance*move)
    return rotation,centre,shift


def moved(raw,mask,kind,index):
    require(raw.ndim==3 and mask.shape==raw.shape and mask.dtype==np.bool_ and mask.any()
            and np.isfinite(raw).all(),'Invalid source or training mask')
    rot,centre,shift=pose(raw.shape,kind,index)
    a,b=MOTION[kind][0]
    loc=np.argwhere(mask.any(axis=3-a-b)).astype(float)
    # Projection to the plane of movement is exact. The other coordinate cannot change.
    xy=centre[[a,b]]
    after=np.einsum('ij,nj->ni',rot[np.ix_((a,b),(a,b))],loc-xy)+xy+shift[[a,b]]
    if np.any(after<0) or np.any(after>np.asarray(raw.shape)[[a,b]]-1):
        raise FieldOfView('Rigid transform would move estimated tissue outside the array')
    offset=centre-np.einsum('ij,j->i',rot.T,centre+shift)
    return ndimage.affine_transform(np.asarray(raw,'f'),rot.T,offset=offset,order=1,
                                    output_shape=raw.shape,mode='constant',cval=0.,prefilter=False)


def combine(raw,other,kind):
    """Mix complete frequency planes. The unmodified axes need no Fourier transform."""
    require(kind in MOTION and raw.ndim==3 and raw.shape==other.shape and
            np.isfinite(raw).all() and np.isfinite(other).all(),'Invalid band inputs')
    axis,low,high=MOTION[kind][-3:]
    freq=fft.rfftfreq(raw.shape[axis])
    band=(freq>=low)&(freq<high)
    require(band.any() and not band[0],'Missing motion frequencies')
    selector=[slice(None)]*3
    selector[axis]=band
    index=tuple(selector)
    clean=fft.rfft(np.asarray(raw,'f'),axis=axis,workers=1)
    changed=fft.rfft(np.asarray(other,'f'),axis=axis,workers=1)
    clean[index]=changed[index]
    result=np.abs(fft.irfft(clean,n=raw.shape[axis],axis=axis,workers=1))
    require(np.isfinite(result).all() and result.shape==raw.shape,'Invalid motion reconstruction')
    return np.ascontiguousarray(result,dtype='f')


def method(root):
    require(verify_lock(root/'tensors',root/'run')['candidate']=='E','Wrong frozen cohort')
    return dict(version=VERSION,code=digest(Path(__file__)),plan=digest(PLAN),
                release=digest(root/'tensors/index.json'),pilot=digest(root/'run/lock.json'),
                paired=digest(root/'p2/train/index.json'),atlas=anatomy.MODEL_DIGEST,
                sources={m.__name__:digest(Path(m.__file__)) for m in
                         (anatomy,geometry,scan,prepare,fit,paired_views)})


def process(source,path,i,kind,ref):
    require(ref['split']=='train' and kind in MOTION and not source.is_symlink() and
            digest(source)==ref['cache'],'Only designated training inputs may enter P6')
    with np.load(source,allow_pickle=False) as archive:
        raw=archive['volume']
        labels=archive['labels']
        require(str(archive['source'])==ref['sha256'] and str(archive['atlas'])==anatomy.MODEL_DIGEST and
                hashlib.sha256(np.ascontiguousarray(raw)).hexdigest()==ref['pixel'],'Invalid cache')
    row=dict(i=i,view=kind,source=ref['cache'],accepted=False)
    try:
        other=moved(raw,labels>0,kind,i)
    except FieldOfView as error:
        return dict(row,stage='extent',failure=str(error))
    variant=combine(raw,other,kind)
    require(np.ptp(variant)>0 and not np.array_equal(raw,variant),'Motion view ineffective')
    del other,labels,raw
    row['pixel']=hashlib.sha256(variant).hexdigest()
    try:
        estimate,case=scan.analyze(variant,np.eye(4))
    except ValueError as error:
        return dict(row,stage='preparation',failure=str(error)[:180])
    del estimate,variant
    c=case.coverage
    require(c['acquired']==ref['coverage']['acquired'] and c['covered']==c['brain']>0,
            'Missing source planes')
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle,x=case.features)
    tmp.replace(path)
    return dict(row,accepted=True,coverage=c,archive=digest(path))


def validate(row,ref,i,kind,file,seen):
    require(ref['split']=='train' and row['i']==i and row['view']==kind and
            row['source']==ref['cache'] and isinstance(row['accepted'],bool),'Training link changed')
    if row['accepted']:
        c=row['coverage']
        require('failure' not in row and 'pixel' in row and c['covered']==c['brain']>0 and
                c['acquired']==ref['coverage']['acquired'] and not file.is_symlink()
                and row['archive']==digest(file),'Invalid training tensor')
    else:
        require(row['stage'] in ('preparation','extent') and row['failure']
                and not file.exists() and 'archive' not in row and
                ('pixel' in row)==(row['stage']=='preparation'),'Invalid failure record')
    if 'pixel' in row:
        require(row['pixel'] not in seen,'Unexpected pixel reuse')
        seen.add(row['pixel'])


def collect(root,build=False):
    out=root/'motion-training/train'
    private(out)
    older=paired_views.inspect(root,root/'p2','train')
    roster=fit.manifest(root/'tensors')
    seen={r['pixel'] for r in roster}
    seen.update(r['pixel'] for r in older if 'pixel' in r)
    proof=method(root)
    setup=out/'method.json'
    if not setup.exists():
        require(build,'Training method absent')
        write_json(setup,proof)
    require(read(setup)==proof,'Training inputs or method changed')
    records=[]
    for i,ref in enumerate(roster):
        if ref['split']!='train':
            continue
        for kind in MOTION:
            file=out/f'{kind}-{i:03}.npz'
            stamp=file.with_suffix('.json')
            if not stamp.exists():
                require(build and not (out/'index.json').exists(),'Incomplete fitting cache')
                start=time.monotonic()
                source=root/'development'/f'case_{i:03}.npz'
                write_json(stamp,process(source,file,i,kind,ref))
                print(f'P6 · training view {len(records)+1}/64 · {time.monotonic()-start:.1f} s',flush=True)
            row=read(stamp)
            validate(row,ref,i,kind,file,seen)
            records.append(row)
    require(len(records)==64,'Incomplete training views')
    index=out/'index.json'
    report=dict(method=proof,rows=records)
    if not index.exists():
        require(build and method(root)==proof,'Method changed during preparation')
        write_json(index,report)
    require(read(index)==report,'Training receipt changed')
    return records


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    torch.set_num_threads(2)
    collect(cli.parse_args().root,True)
