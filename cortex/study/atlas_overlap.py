"""Physical comparison of binary regions in axis-aligned, possibly cropped MRI grids."""
from __future__ import annotations
from itertools import product
import math
import numpy as np
from scipy.sparse import csr_matrix
from cortex import geometry
from cortex.study.prepare import require


def diagonal(matrix):
    """Accept reversed axes but never silently project a shear or rotation."""
    m=np.asarray(matrix,'d')
    step=geometry.verify(m)
    require(np.allclose(abs(m[:3,:3]),np.diag(step),rtol=0,atol=1e-9),
            'Expected shared orthogonal atlas axes')
    return m[:3,3],np.diag(m)[:3]


def coordinates(indices,grid):
    q=np.asarray(indices)
    origin,step=diagonal(grid)
    require(q.ndim==2 and q.shape[1]==3 and q.dtype.kind in 'iu' and
            (q>=0).all(),'Invalid reference voxel coordinates')
    return origin+q*step,np.abs(step)


def first_and_second(physical,width,display):
    """Decompose each narrow source interval over at most two display cells."""
    z=np.asarray(physical,'d')
    w=np.asarray(width,'d')
    origin,step=diagonal(display)
    require(z.ndim==2 and z.shape[1]==3 and np.isfinite(z).all() and
            w.shape==(3,) and (w>0).all() and (w<=abs(step)).all(),
            'Reference cells must be no wider than display cells')
    left=(z-origin)/step+.5-.5*w/abs(step)
    require(np.abs(left).max(initial=0)<2**30,'Unsupported coordinate range')
    pos=np.floor(left).astype('int64')
    first=np.minimum(w,(pos+1-left)*abs(step))
    require((first>=0).all() and (first<=w).all(),'Negative physical overlap')
    return pos,np.stack([first,w-first])


def parts(physical,width,display,mask):
    """Physical volume intersecting the mask, inside its grid, and total."""
    require(mask.ndim==3 and mask.dtype==np.bool_ and min(mask.shape)>0,
            'Expected binary 3D mask')
    pos,widths=first_and_second(physical,width,display)
    total=len(pos)*float(np.prod(width))
    overlap=inside=integral=0.
    for offset in product((0,1),repeat=3):
        cells=pos+offset
        x,y,z=offset
        amount=widths[x,:,0]*widths[y,:,1]*widths[z,:,2]
        integral+=float(amount.sum())
        valid=((cells>=0)&(cells<mask.shape)).all(axis=1)&(amount>0)
        if not valid.any():
            continue
        weight=amount[valid]
        inside+=float(weight.sum())
        overlap+=float(weight[mask[tuple(cells[valid].T)]].sum())
    require(math.isclose(total,integral,rel_tol=1e-10,abs_tol=1e-8)
            and 0<=overlap<=inside+1e-8 and inside<=total+1e-8,
            'Reference volume not conserved')
    return min(overlap,total),min(inside,total),total


def check_projection(indices,grid,display,mask):
    """Independent integration. Restrict calculations to the two bounding boxes.

    Starting from the coarser prediction, evaluate its physical integral over
    the manual box with 3 separable interval operators, then gather at labels.
    This does not reuse the two-neighbour rule of parts().
    """
    q=np.asarray(indices)
    pred=np.argwhere(mask)
    if not len(q) or not len(pred):
        return 0.
    a,b=q.min(0),q.max(0)+1
    c,d=pred.min(0),pred.max(0)+1
    require(np.prod(b-a,dtype='d')<=30_000_000,'Unexpected reference extent')
    ref_origin,ref_step=diagonal(grid)
    p_origin,p_step=diagonal(display)
    work=mask[tuple(slice(i,j) for i,j in zip(c,d,strict=True))].astype('d')
    for k in range(3):
        ref=(ref_origin[k]+ref_step[k]*np.arange(a[k],b[k]))[:,None]
        projected=(p_origin[k]+p_step[k]*np.arange(c[k],d[k]))[None,:]
        lengths=.5*(abs(ref_step[k])+abs(p_step[k]))-np.abs(ref-projected)
        weights=csr_matrix(np.clip(lengths,0.,min(abs(ref_step[k]),abs(p_step[k]))))
        work=geometry.reduce_axis(work,weights,k)
    return float(work[tuple((q-a).T)].sum())


def side(indices,grid,prediction,display,own,other):
    """Compare one complete reference label to both predicted hemispheres."""
    require(own!=other and len(indices)>0 and prediction.ndim==3 and
            prediction.dtype.kind in 'iu','Invalid region')
    pts,w=coordinates(indices,grid)
    mask=prediction==own
    same,inside,volume=parts(pts,w,display,mask)
    crossed=parts(pts,w,display,prediction==other)[0]
    independent=check_projection(indices,grid,display,mask)
    require(math.isclose(same,independent,rel_tol=1e-9,abs_tol=1e-7),
            'Independent overlap disagrees')
    active=np.argwhere(mask)
    origin,step=diagonal(display)
    predicted=len(active)*float(abs(np.prod(step)))
    center=pts.mean(0)
    approx=origin+step*active.mean(0) if len(active) else None
    return dict(reference=volume,predicted=predicted,intersection=same,crossed=crossed,
                outside=max(0.,volume-inside),integration_error=abs(same-independent),
                centroid_mm=float(np.linalg.norm(approx-center)) if approx is not None else None,
                reference_r=float(center[2]),predicted_r=float(approx[2]) if approx is not None else None)


def statistics(sides):
    """Combine volumes before division. Never treat sides as independent cases."""
    require(len(sides) in (1,2),'One label or one bilateral pair required')
    manual,pred,match,out=(sum(r[k] for r in sides) for k in
                           ('reference','predicted','intersection','outside'))
    require(np.isfinite([manual,pred,match,out]).all() and manual>0 and
            0<=match<=min(manual,pred)+1.e-7 and 0<=out<=manual+1.e-7,'Incompatible label volumes')
    c=[r['centroid_mm'] for r in sides if r['centroid_mm'] is not None]
    common=dict(dice=2*match/(manual+pred),recall=match/manual,
                precision=match/pred if pred else None,
                relative=pred/manual-1,absolute=abs(pred/manual-1),
                centroid_mm=sum(c)/len(c) if len(c)==len(sides) else None,
                outside_fraction=out/manual,manual_mm3=manual,predicted_mm3=pred)
    if len(sides)==2:
        a,b=sides
        cross=a['crossed']+b['crossed']
        require(a['reference_r']<b['reference_r'] and 0<=cross<=min(manual,pred)+1.e-7,
                'Reference sides do not match coordinates')
        common['crossed_dice']=2*cross/(manual+pred)
        common['reversed']=None if not c or len(c)!=2 else int(a['predicted_r']>=b['predicted_r'])
    return common
