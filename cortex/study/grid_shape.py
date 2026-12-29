"""WHV-L5. Continuous physical moments of unions of labeled source voxels."""
from __future__ import annotations

from math import log, pi

import numpy as np

from cortex import geometry
from cortex.study import center_sampling as groups, center_space as fields
from cortex.study.prepare import require


LABELS = ((17,53),(18,54))
MINIMUM = 10
FEATURES = ('negative_hippo','negative_amygdala','negative_cortex','lateral','horn_share',
            'hippo_middle_short','hippo_long_middle','hippo_fill',
            'amygdala_middle_short','amygdala_long_middle','amygdala_fill')


def physical(indices,basis):
    """Disjoint unit cells transformed by a single nonsingular linear map."""
    x=np.asarray(indices)
    a=np.asarray(basis,dtype=np.float64)
    require(x.ndim==2 and x.shape[1]==3 and len(x)>0 and np.issubdtype(x.dtype,np.integer)
            and np.all((x>=0)&(x<10000)),'Invalid solid coordinates')
    require(a.shape==(3,3) and np.isfinite(a).all() and np.max(abs(a))<100 and
            np.linalg.cond(a)<1.e5,'Invalid voxel basis')
    d=np.abs(np.linalg.det(a))
    require(d>0,'No physical volume')
    # The caller obtains the indices from nonzero on a binary mask.
    z=x-x.mean(0)
    central=np.einsum('ki,kj->ij',z,z)/len(x)+np.eye(3)/12.
    matrix=np.einsum('ai,ij,bj->ab',a,central,a)
    require(np.allclose(matrix,matrix.T,atol=1.e-10,rtol=1.e-13),'Asymmetric moment')
    return float(d*len(x)),.5*(matrix+matrix.T)


def descriptor(volume,matrix):
    """Log axis ratios and log equivalent-ellipsoid filling fraction."""
    require(volume>0 and np.isfinite(volume) and matrix.shape==(3,3) and
            np.isfinite(matrix).all() and np.array_equal(matrix,matrix.T),
            'Invalid physical measurements')
    lam=np.linalg.eigvalsh(matrix)
    require(np.all(lam>0),'Second moment lost rank')
    logs=np.log(lam)
    fill=log(volume)-log(4*pi/3)-1.5*log(5)-.5*logs.sum()
    require(np.isfinite(fill) and fill<=1.e-10,'Equivalent ellipsoid volume too small')
    return np.r_[.5*np.diff(logs),fill]


def shape(labels,frame,counts):
    """Two sides contribute equally, including the smaller of the two masks."""
    geometry.verify(frame)
    pairs=[]
    for codes in LABELS:
        sides=[]
        for k in codes:
            indices=np.argwhere(labels==k)
            require(len(indices)==counts[k] and len(indices)>=MINIMUM,'Invalid anatomical support')
            v,c=physical(indices,frame[:3,:3])
            sides.append(descriptor(v,c))
        pairs.extend(np.mean(sides,axis=0))
    features=np.asarray(pairs)
    require(features.shape==(6,) and np.isfinite(features).all(),'Incomplete shape terms')
    return features


def paired(row,source,reference):
    """Eligibility is joint across grids. A prior failure cannot acquire a score."""
    if not row['accepted']:
        require(source is None and reference is None,'Unexpected measurements after source failure')
        return None,'upstream'
    record=fields.changes(row,source)
    require(record==reference,'Both grids must agree with the original L2 record')
    original,a,display,b,_=source
    counts=[np.bincount(y.ravel(),minlength=61) for y in (original,display)]
    modes=[all(c[i]>=MINIMUM for pair in LABELS for i in pair) for c in counts]
    if not all(modes):
        return None,('both' if not any(modes) else 'native' if not modes[0] else 'display')
    shapes=np.stack([shape(original,a,counts[0]),shape(display,b,counts[1])])
    volumes=groups.shape_terms([record['fractions'],record['alternate']])
    out=np.concatenate([volumes,shapes],axis=1)
    require(out.shape==(2,len(FEATURES)) and np.isfinite(out).all(),'Bad paired features')
    if record['same']:
        require(np.array_equal(out[0],out[1]),'Identical fields gave different measurements')
    return out,None
