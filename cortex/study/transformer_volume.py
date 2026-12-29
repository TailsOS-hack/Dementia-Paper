"""WHV-T2. A complete 96-cube with a checked landmark transform and LAS patch order."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import math
from pathlib import Path

import numpy as np

from cortex import geometry
from cortex.study import (brainlat_prepare as prep,center_capture as native,
                          fit,harmony_prepare)
from cortex.study.prepare import digest,require


PLAN=native.PLAN.parent/'transformer-study.md'
ROOT=Path(__file__).resolve().parents[1]
ATLAS=ROOT/'atlas'/'MNI152_T1.nii.gz'
TEMPLATE=ROOT/'demo'/'reference.gz'
MNI='421a10e872fd6cadae7f61d358dffbcc1795a497d61ee76c5dda2503e1a1e9e6'
LABELS='3e1ef1b56f07d946644d423d01ed9a904f9055ca633b6fa382d6524b2463c5fa'
LANDMARKS=(2,41,3,42,7,46,8,47,10,49,11,50,12,51,13,52,16)
LOCAL=(17,53,5,44,18,54)
# In the internal SAR order. The final 96-cube is transposed and flipped once.
CENTRE=np.array([11.5,-16.5,-.5])
WIDTHS=np.array([162.,206.,170.])
SHAPE=(96,)*3
OFFSET=np.array(list(itertools.product((-.25,.25),repeat=3)))


class Unsupported(ValueError):
    """Prespecified T2-only technical exclusion, retained in the denominator."""


def occupied(labels):
    require(labels.ndim==3 and labels.dtype==np.uint8 and labels.any(),'Invalid label field')
    ijk=np.nonzero(labels)
    return np.column_stack(ijk),labels[ijk]


def centres(coords,ids,frame):
    geometry.verify(frame)
    require(coords.shape==(len(ids),3) and len(coords)>0,'Invalid landmark field')
    counts=np.bincount(ids,minlength=61)[list(LANDMARKS)]
    if np.min(counts)<10:
        raise Unsupported('insufficient landmark voxels')
    means=np.column_stack([np.bincount(ids,weights=u,minlength=61)[list(LANDMARKS)]/counts
                           for u in coords.T])
    xyz=geometry.apply(frame,means)
    if xyz[0,2]>=xyz[1,2]:
        raise Unsupported('hemisphere order')
    return xyz


def target(labels):
    # The display field increases in SAR directions. The MNI reference has an
    # RAS origin of (-98,-134,-72) and a one-millimeter step.
    require(labels.shape==(189,233,197),'Unexpected template shape')
    return centres(*occupied(labels),geometry.axis_matrix((-72.,-134.,-98.),1.))


def reference(atlas=ATLAS,scene_file=TEMPLATE):
    import nibabel as nib
    from cortex import scene
    require(not atlas.is_symlink() and digest(atlas)==MNI and not scene_file.is_symlink() and
            scene_file.stat().st_size<80_000_000,'Unverified reference')
    image=nib.load(atlas)
    require(image.shape==(197,233,189) and
            np.array_equal(image.affine,geometry.axis_matrix((-98.,-134.,-72.),1.)),
            'Unexpected reference orientation')
    metadata,arrays=scene.decode(scene_file.read_bytes())
    return verified_field(metadata,arrays['labels'])


def verified_field(metadata,labels):
    require(metadata['mode']=='template' and metadata['analysis'] is None and
            metadata['dims']==[189,233,197] and metadata['anatomy'] and
            metadata['transform']==[[1.,0.,0.,0.],[0.,-1.,0.,232.],[0.,0.,-1.,196.],[0.,0.,0.,1.]]
            and native.pixel_hash(labels)==LABELS,
            'Expected the fixed MNI anatomical label field')
    return target(labels)


def rigid(subject,atlas):
    require(subject.shape==atlas.shape==(len(LANDMARKS),3) and
            np.isfinite([subject,atlas]).all(),'Invalid control points')
    a,b=subject.mean(0),atlas.mean(0)
    matrix=np.einsum('ni,nj->ij',subject-a,atlas-b,optimize=False)
    u,s,vh=np.linalg.svd(matrix)
    require(s[-1]>1.e-6,'Landmarks do not span space')
    correction=np.eye(3)
    correction[-1,-1]=1 if np.linalg.det(vh.T@u.T)>0 else -1
    r=vh.T@correction@u.T
    require(abs(np.linalg.det(r)-1)<1.e-10 and np.allclose(r.T@r,np.eye(3),rtol=0.,atol=1.e-10),
            'Improper anatomical alignment')
    h=np.eye(4)
    h[:3,:3]=r
    h[:3,3]=b-r@a
    residual=geometry.apply(h,subject)-atlas
    error=math.sqrt(float(np.square(residual).sum()/len(atlas)))
    angle=math.degrees(math.acos(float(np.clip((np.trace(r)-1.)*.5,-1,1))))
    if angle>45.+1.e-9:
        raise Unsupported('head rotation')
    if error>15.:
        raise Unsupported('landmark mismatch')
    return h,angle,error


def frame_for(coords,transformed):
    """Use the precise extrema of occupied voxel centers plus half-cell widths."""
    geometry.verify(transformed)
    require(coords.ndim==2 and coords.shape[1]==3 and len(coords)>0,'Missing occupied coordinates')
    half=np.abs(transformed[:3,:3]).sum(axis=1)*.5
    lo,hi=np.full(3,np.inf),np.full(3,-np.inf)
    for j in range(0,len(coords),65536):
        xyz=geometry.apply(transformed,coords[j:j+65536])
        lo=np.minimum(lo,xyz.min(0))
        hi=np.maximum(hi,xyz.max(0))
    radius=np.maximum(CENTRE-lo,hi-CENTRE)+half
    factor=max(1.,float(np.max(radius/(46.*WIDTHS/96.))))
    if factor>1.5:
        raise Unsupported('expanded field required')
    step=WIDTHS*factor/96.
    margin=float(np.min(48.-radius/step))
    require(margin>=2.-1.e-9,'Truncated foreground')
    return geometry.axis_matrix(CENTRE-47.5*step,step),factor,margin


def as_las(x):
    require(x.shape==SHAPE,'Incorrect target')
    return np.ascontiguousarray(x.transpose(2,1,0)[::-1])


def patch_counts(values):
    require(values.shape==SHAPE and (values>=0).all() and np.isfinite(values).all(),
            'Invalid patch occupancy')
    blocks=values.reshape(6,16,6,16,6,16).sum(axis=(1,3,5),dtype='d')
    require(np.isclose(blocks.sum(),values.sum(dtype='d'),atol=1.e-8,rtol=1.e-12),
            'Tiling changed the total')
    return blocks.ravel()


def integrate(coords,ids,signal,mapping):
    """Accumulate all three fields with identical quadrature points."""
    n=len(coords)
    require(signal.shape==ids.shape==(n,) and n>0 and np.isfinite(signal).all() and
            np.min(signal)>0,'Incorrect foreground signal')
    focus=np.isin(ids,LOCAL)
    if not focus.any():
        raise Unsupported('missing local occupancy')
    ratio=abs(float(np.linalg.det(mapping[:3,:3])))
    scale=ratio/8
    require(math.isfinite(scale) and scale>0,'Invalid volume scale')
    shifts=np.einsum('ij,kj->ki',mapping[:3,:3],OFFSET,optimize=False)
    size=math.prod(SHAPE)
    out=np.zeros((3,size),dtype='d')
    for j in range(0,n,65536):
        u=slice(j,j+65536)
        mid=geometry.apply(mapping,coords[u])
        local=focus[u]
        for shift in shifts:
            idx=np.floor(mid+shift+.5).astype('i')
            require((idx>=0).all() and (idx<96).all(),'Lost a tissue subcell')
            q=np.ravel_multi_index(idx.T,SHAPE)
            out[0]+=np.bincount(q,weights=signal[u],minlength=size)
            out[1]+=np.bincount(q,minlength=size)
            if local.any():
                out[2]+=np.bincount(q[local],minlength=size)
    out*=scale
    truth=ratio*np.array([signal.sum(dtype='d'),n,focus.sum()])
    error=np.abs(out.sum(1)-truth)/truth
    require(np.max(error)<1.e-10 and np.all(out[2]<=out[1]) and
            np.array_equal(out[0]>0,out[1]>0),'Quadrature lost tissue or signal')
    return [as_las(x.reshape(SHAPE)) for x in out],float(error.max())


@dataclass
class Ready:
    image: np.ndarray
    weights: np.ndarray
    properties: dict


def normalize(planes):
    signal,mask,local=planes
    valid=mask>0
    scale=signal[valid].std()
    if scale<1.e-8:
        raise Unsupported('constant occupied signal')
    normalized=np.zeros(SHAPE,'f')
    normalized[valid]=(signal[valid]-signal[valid].mean())/scale
    require(np.isfinite(normalized).all() and abs(float(normalized[valid].mean(dtype='d')))<1.e-6
            and abs(float(normalized[valid].std(dtype='d'))-1.)<1.e-6,'Intensity scaling failed')
    patches=patch_counts(local)
    require(patches.sum()>0,'Missing local tissue')
    occupancy=patch_counts(mask)
    require(np.all(patches<=occupancy+1.e-9),'Local tissue outside the foreground')
    return normalized,patches/patches.sum(),int((occupancy>0).sum())


def build(raw,labels,matrix,record,atlas):
    require(raw.shape==labels.shape and np.isfinite(raw).all(),'Source arrays do not agree')
    coords,ids=occupied(labels)
    counts=[int(np.count_nonzero(np.bincount(i))) for i in coords.T]
    require(counts==record['brain_axes'] and counts[0]==record['coverage']['covered'],
            'Tissue-plane mismatch')
    landmarks=centres(coords,ids,matrix)
    transform,angle,rms=rigid(landmarks,atlas)
    source=transform@matrix
    grid,expansion,margin=frame_for(coords,source)
    m=record['metrics']
    require(m['white']>m['gray']>m['fluid'],'Contrast reference changed')
    signal=raw[tuple(coords.T)].astype('d')
    signal=np.clip((signal-m['fluid'])/(m['white']-m['fluid']),-.25,1.5)+.5
    mapping=np.linalg.solve(grid,source)
    values,error=integrate(coords,ids,signal,mapping)
    image,weights,patches=normalize(values)
    props=dict(angle=angle,rms=rms,expansion=expansion,margin=margin,patches=patches,
               local=int((weights>0).sum()),axes=counts,error=error,
               transform=transform.tolist(),frame=grid.tolist())
    return Ready(image,weights,props)


def original(root,record):
    src=record['origin']
    i=src['index']
    if src['center']=='Besga':
        manifest=fit.manifest(root/'tensors')[i]
        path=root/'development'/f'case_{i:03}.npz'
        require(manifest['split']=='train' and src['digest']==manifest['tensor'] and
                not path.is_symlink() and digest(path)==manifest['cache'],'Source beyond training')
        with np.load(path,allow_pickle=False) as f:
            x=f['volume']
        require(hashlib.sha256(np.ascontiguousarray(x)).hexdigest()==manifest['pixel'],
                'Training source changed')
        return x,np.eye(4)
    require(src['center'] in prep.release.SELECTED and not src['issues'],'Unapproved center')
    path=root/'bl-development'/'images'/f'{i:04}.nii'
    require(not path.is_symlink() and digest(path)==src['digest'],'Clinical input differs')
    return harmony_prepare.volume(path)


def input_for(root,record,receipt,atlas):
    require(record['accepted'] and receipt is not None,'Cannot prepare unsupported input')
    labels,frame,_,_=native.load(root/native.FOLDER/'fields',record,receipt)
    raw,affine=original(root,record)
    require(np.array_equal(frame,affine),'Original coordinates changed')
    return build(raw,labels,affine,record,atlas)
