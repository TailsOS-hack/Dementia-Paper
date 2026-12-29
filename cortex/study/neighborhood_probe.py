"""WHV-L13. A signed field for the correction only, plus matched falsification tests.

Map positions are cell centers in the internal superior, anterior, right frame.
No interpretation of regional disease or diagnosis follows from these sums.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from cortex import geometry
from cortex.study import (center_capture as cache, neighborhood as n,
                          neighborhood_lock as locked)
from cortex.study.prepare import require, digest


SEED=691313
TOLERANCE=1.e-6
CONSERVATION=1.e-10
VARIANTS=('axes','low','high','support')


def frame(source):
    """Field element i is centered at 2i+1/2 on the 64-grid, never at 2i."""
    src=np.asarray(source,dtype='d')
    geometry.verify(src)
    target=src.copy()
    target[:3,:3]=2.*src[:3,:3]
    target[:3,3]=geometry.apply(src,np.full(3,.5))
    # Compare all centers with the midpoint of the first and last source voxel.
    q=np.indices((n.SIDE,)*3).reshape(3,-1).T
    centers=geometry.apply(target,q)
    mid=(geometry.apply(src,2*q)+geometry.apply(src,2*q+1))/2
    require(np.allclose(mid,centers,rtol=0.,atol=1.e-10)
            and np.allclose(geometry.apply(src,geometry.bounds((64,)*3)),
                            geometry.apply(target,geometry.bounds((32,)*3)),rtol=0.,atol=1.e-10),
            'Displaced native field')
    return target


def signed(model,x,p,expected):
    """Differentiate the actual head. Reconstruct independently from its parameters."""
    require(x.shape==(1,n.CELLS,30) and p.shape==(1,9,n.CELLS) and x.dtype==p.dtype==torch.float64
            and not model.training and np.isfinite(expected),'Incorrect correction input')
    with torch.no_grad():
        values=model.activations(x)
    a=values.detach().requires_grad_(True)
    out=model.output(a,p)
    require(out.item()==expected, 'Signed path changed a frozen member logit')
    auto=torch.autograd.grad(out.sum(),a)[0][0].detach().numpy()
    cell=a[0].detach().numpy()
    coefficients=model.head.weight.detach().numpy().reshape(9,8)
    analytic=np.einsum('ri,rc->ic',p[0].numpy(),coefficients,optimize=False)
    field=np.einsum('ic,ic->i',cell,analytic,optimize=False)
    other=np.einsum('ic,ic->i',cell,auto,optimize=False)
    bias=model.head.bias.item()
    errors=dict(gradient=float(np.abs(auto-analytic).max()),field=float(np.abs(other-field).max()),
                reconstruction=abs(float(field.sum())+bias-expected))
    require(np.isfinite(field).all() and max(errors.values())<CONSERVATION
            and np.all(field[p[0,0].numpy()==0]==0), 'Gradient or field sum changed')
    return field,bias,errors


def ensemble(models,x,p,adjustments,baseline,score):
    require(len(models)==3 and locked.combine(baseline,adjustments)==score,
            'Wrong reference logit or members')
    total=np.zeros(n.CELLS,dtype='d')
    intercept=[]
    errors={}
    for member,expected in zip(models,adjustments,strict=True):
        field,bias,maxima=signed(member,x,p,expected)
        total+=field/3
        intercept.append(bias)
        for k,v in maxima.items():
            errors[k]=max(errors.get(k,0.),v)
    offset=math.fsum(intercept)/3
    net=float(total.sum())
    errors['combined']=abs(math.fsum([baseline,offset,net,-score]))
    require(errors['combined']<CONSERVATION, 'Cannot recover ensemble logit')
    return total.reshape((n.SIDE,)*3),dict(baseline=baseline,intercept=offset,
                positive=float(total[total>0].sum()),negative=float(total[total<0].sum()),
                net=net,errors=errors,original=score,members=adjustments)


def permute(grid,order):
    require(order.shape==(n.CELLS,) and np.issubdtype(order.dtype,np.integer) and
            np.array_equal(np.sort(order),np.arange(n.CELLS)), 'Not a bijection of the grid')
    return grid.reshape(10,-1)[:,order].reshape(grid.shape).copy(order='C')


def trials(grid,index):
    """Identical changes across conditions. Move all channels together in both shuffles."""
    n.check_grid(grid)
    require(type(index)==int and index>=0,'Unknown roster position')
    rng=np.random.default_rng([SEED,index])
    active=np.flatnonzero(grid[1].ravel()>0)
    schedule=np.arange(n.CELLS)
    schedule[active]=rng.permutation(active)
    shuffled=permute(grid,schedule)
    require(np.array_equal(shuffled[1]>0,grid[1]>0),'Changed occupied support')
    result={'axes':grid.transpose(0,3,1,2)[:,::-1,:,::-1].copy(),'support':shuffled,
            'all':permute(grid,rng.permutation(n.CELLS))}
    for key,gain in [('low',.85),('high',1.15)]:
        a=grid.copy()
        a[0]*=gain
        result[key]=a
    return result


@torch.no_grad()
def challenge(models,arm,variants,summary):
    require(arm in n.ARMS and set(variants)==set(VARIANTS)|{'all'}, 'Missing challenge')
    before=summary['original']
    keys=(*VARIANTS,'all') if arm=='Set' else VARIANTS
    outputs={}
    for key in keys:
        g=variants[key]
        raw=locked.corrections(models,locked.array(g,arm),locked.weight(g))
        z=locked.combine(summary['baseline'],raw)
        worst=max(abs(a-b) for a,b in zip(raw,summary['members'],strict=True))
        if key=='axes' or (arm=='Set' and key in ('support','all')):
            require(worst<=TOLERANCE, 'Invariance check failed')
        if arm=='Labels' and key in ('low','high'):
            require(worst==0 and z==before, 'Direct MRI influenced tissue-only input')
        outputs[key]=dict(members=raw,score=z,change=z-before,absolute=abs(z-before),
                          worst=worst,flip=(z>=0)!=(before>=0))
    return outputs


def save(path,fields,grid):
    tmp=path.with_suffix('.pending')
    require(path.suffix=='.npz' and not path.is_symlink() and not tmp.is_symlink()
            and fields.shape==(3,32,32,32) and np.isfinite(fields).all()
            and grid.shape==(4,4) and np.isfinite(grid).all(), 'Invalid field archive')
    if not path.exists():
        with tmp.open('wb') as f:
            np.savez_compressed(f,grid=grid,fields=fields)
        tmp.replace(path)
    with np.load(path,allow_pickle=False) as f:
        require(set(f.files)=={'fields','grid'} and np.array_equal(fields,f['fields'])
                and np.array_equal(grid,f['grid']), 'Stored field or geometry changed')
    return digest(path)


def probe(folder,i,models,row,g,parts,values):
    require(set(models)==set(parts)==set(n.ARMS) and set(values)==set(locked.ARMS)
            and row['i']==i and row['accepted'] and len(values['J'])==1,'Wrong field assignment')
    p=locked.weight(g)
    edits=trials(g,i)
    maps=[]
    info={}
    for arm in n.ARMS:
        field,item=ensemble(models[arm],locked.array(g,arm),p,parts[arm],
                            values['J'][0],values[arm][0])
        item['changes']=challenge(models[arm],arm,edits,item)
        maps.append(field)
        info[arm]=item
    path=folder/f'{i:03}.npz'
    digest_=save(path,np.stack(maps),frame(row['grid']))
    record=dict(i=i,file=digest_,arms=info)
    cache.store(path.with_suffix('.json'),record)
    return record
