"""L1S follow-up. Keep the floor, model and segmentation fixed.

The test signal is formed after normalization. This module contains no
patient selection, scan access, calibration fitting or output storage.
"""
from __future__ import annotations

from copy import deepcopy
import itertools

import numpy as np
import torch

from cortex import geometry, networks, sensitivity
from cortex.study.prepare import require

FLOOR = sensitivity.FLOOR
STEP = 1. / 32.


def class_counts(pixels, mass):
    """Count only foreground. A zero and a positive sub-threshold value differ."""
    require(pixels.shape==mass.shape and pixels.ndim==1 and pixels.dtype.kind in 'ui'
            and (pixels>=0).all() and np.isfinite(mass).all() and (mass>=0).all()
            and np.all((pixels>0)|(mass==0)), 'Invalid plane profile')
    valid=mass[pixels>0]
    out=dict(zero=int((valid==0).sum()), weak=int(((valid>0)&(valid<=FLOOR)).sum()),
             active=int((valid>FLOOR).sum()))
    require(len(valid)>0 and sum(out.values())==len(valid),'Empty or inconsistent foreground')
    return out


def matched(pixels, mass):
    """Find the closest counterpart without using group or outcome information."""
    class_counts(pixels,mass)
    active=np.flatnonzero(mass>FLOOR).tolist()
    unresponsive=np.flatnonzero((pixels>0)&(mass<=FLOOR)).tolist()
    result=[]
    for i in unresponsive:
        def priority(j):
            return abs(int(pixels[i])-int(pixels[j])),abs(i-j),j
        j=min(active,key=priority) if active else None
        result.append((i,j))
    return result


def compare(actual, target):
    """Single bound for two arrays measured in the same units."""
    a=np.asarray(actual,dtype='d')
    b=np.asarray(target,dtype='d')
    require(a.shape==b.shape and a.size and np.isfinite(a).all() and np.isfinite(b).all(),
            'Malformed comparison')
    scale=float(max(np.abs(a).max(),np.abs(b).max()))
    error=float(np.abs(a-b).max())
    limit=FLOOR+1.e-3*scale
    require(error<=limit,'Inconsistent score and logit calculations')
    return dict(maximum=error,scale=scale,bound=limit)


def tensors(members,x,slope,offset):
    require(len(members)==3 and x.ndim==5 and len(x)==1 and slope>0 and
            np.isfinite([slope,offset]).all(),'Invalid ensemble')
    logits=[m(x) for m in members]
    mean=torch.stack(logits).mean(0)
    score=networks.score(logits,slope,offset)
    require(mean.shape==score.shape==(1,) and torch.isfinite(mean).all() and
            torch.isfinite(score).all(),'Missing ensemble output')
    return mean,score


def gradients(ensemble,x,reference):
    with torch.enable_grad():
        u=ensemble._input(x).detach().requires_grad_(True)
        raw,score=tensors(ensemble.models,u,ensemble.slope,ensemble.offset)
        require(raw.item()==reference['raw'] and score.item()==reference['p'],
                'Score differs from the sealed member outputs')
        d=torch.autograd.grad(score[0],u,retain_graph=True)[0][0,0].detach().numpy().copy()
        g=torch.autograd.grad(raw[0],u)[0][0,0].detach().numpy().copy()
    factor=reference['p']*(1.-reference['p'])*ensemble.slope
    return d,g,factor,compare(d,g.astype('d')*factor)


def profiles(projector,mask,d,g,factor,original):
    """All source planes, signed sums and absolute sums. No display interpolation."""
    require(mask.dtype==bool and mask.shape==projector.shape and d.shape==g.shape==projector.target
            and np.isfinite(factor) and factor>=0,'Invalid study coordinates')
    reduce=sensitivity.orthogonal if projector.axis else sensitivity.oblique
    pixels=mask.sum((1,2))
    sd,ad=reduce(projector,d,mask)
    sg,ag=reduce(projector,g,mask)
    check=dict(signed=compare(sd,factor*sg),magnitude=compare(ad,factor*ag))
    score,raw=class_counts(pixels,ad),class_counts(pixels,ag)
    require(original['active']==score['active'] and
            np.isclose(original['total'],ad.sum(),rtol=1.e-11,atol=FLOOR),
            'Source response did not reproduce the previous count')
    selected=matched(pixels,ad)
    data=dict(tissue=int((pixels>0).sum()),score=score,raw=raw,checks=check,
              comparators=len(set(j for _,j in selected if j is not None)),
              missing=sum(j is None for _,j in selected))
    return data,selected,pixels,ad,ag


def source_plane(p,mask,i,g):
    """Reconstruct signed native gradients on the requested plane only.

    Aligned images use the same interval matrices as the forward integration.
    Oblique images use the actual subcell centers before rounding to target bins.
    """
    require(mask.dtype==bool and mask.shape==p.shape and g.shape==p.target and
            type(i) is int and 0<=i<len(mask) and mask[i].any() and np.isfinite(g).all(),
            'Bad response plane')
    if p.axis:
        values=g.astype('d')
        for j in (2,1,0):
            values=geometry.reduce_axis(values,p.matrices[j].T.tocsr(),j)
        values=np.transpose(values,p.orientation[:,0].astype(int))
        for axis,(_,sign) in enumerate(p.orientation):
            if sign<0:
                values=np.flip(values,axis=axis)
        require(values.shape==mask.shape,'Unrecovered plane coordinates')
        return values[i][mask[i]]
    selected=np.argwhere(mask[i])
    loc=np.column_stack((np.full(len(selected),i),selected))
    centers=geometry.apply(p.mapping,loc)
    values=np.zeros(len(loc))
    for f in itertools.product((-.25,.25),repeat=3):
        idx=np.floor(centers+p.mapping[:3,:3]@f+.5).astype('i')
        require(((idx>=0)&(idx<p.target)).all(),'Truncated perturbation')
        values+=g[tuple(idx.T)]
    return values*(p.ratio/8)


def perturbation(p,mask,i,g,target):
    signed=source_plane(p,mask,i,g)
    source=np.zeros(mask.shape,dtype='f')
    source[i][mask[i]]=1
    volume=p.push(source)
    expected=len(signed)*p.ratio
    require(expected>0 and np.isclose(volume.sum(dtype='d'),expected,rtol=1.e-5,atol=0),
            'Incomplete tissue conservation on a plane')
    source[i][mask[i]]=np.where(signed<0,-1.,1.)
    direction=p.push(source)
    require((np.abs(direction)<=volume+1.e-6).all(),'Excess signal in projection')
    value=float(np.sum(g.astype('d')*direction,dtype='d'))
    direct=float(np.abs(signed).sum())
    compare(value,direct)
    compare(direct,target)
    return direction,dict(volume_error=abs(float(volume.sum(dtype='d'))/expected-1.),
                          target=float(target),direct=direct,projection=value)


@torch.no_grad()
def symmetric(ensemble,x,direction,raw_grad,reference):
    """Evaluate both signed changes in both precisions without modifying a fit."""
    require(x.ndim==4 and x[0].shape==direction.shape==raw_grad.shape and
            x.dtype==np.float32 and np.isfinite(x).all() and np.isfinite(direction).all()
            and np.isfinite(raw_grad).all(), 'Invalid perturbation')
    s,t=ensemble.slope,ensemble.offset
    derivative=float(np.sum(raw_grad.astype('d')*direction,dtype='d'))
    first_order=STEP*derivative
    values={}
    for tag,dtype in [('working',torch.float32),('double',torch.float64)]:
        members=ensemble.models if tag=='working' else [deepcopy(m).double().eval() for m in ensemble.models]
        original=torch.tensor(x,dtype=dtype).unsqueeze(0)
        impulse=STEP*torch.tensor(direction,dtype=dtype)
        results=[]
        for amount in [0,1,-1]:
            altered=original.clone()
            if amount:
                altered[0,0].add_(impulse,alpha=amount)
            raw,score=tensors(members,altered,s,t)
            results.append(dict(raw=raw.item(),p=score.item()))
        if tag=='working':
            require(all(results[0][k]==reference[k] for k in ('raw','p')),
                    'Baseline logit or AD score changed')
        row={}
        for k in ('raw','p'):
            z,a,b=[r[k] for r in results]
            delta=(a-b)/2
            expected=first_order if k=='raw' else first_order*reference['p']*(1-reference['p'])*s
            row[k]=dict(baseline=z-reference[k],positive=a-z,negative=b-z,half=delta,
                        peak=max(abs(a-z),abs(b-z)),tied=a==z==b,linear=expected,
                        error=abs(delta-expected))
        values[tag]=row
    return values
