"""Placement and signed-field checks for L11. No clinical decisions or training.

Keep local maps on the two coordinate charts of the 1 mm label grid.
Write only private fields. The effective centers are not tissue boundaries.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_capture as cache, temporal_network as net,
                          temporal_cells as cells, temporal_lock as locks,
                          temporal_check as checks)
from cortex.study.prepare import require, digest


def positions(centers):
    """Map a local last-layer index into label-grid voxel coordinates.

    A 4-wide kernel with padding one shifts the first center by 0.5 cells.
    After two stride-two layers this gives 1.5 fine cells, or 3.5 mm from
    the first voxel center. A padded 3-wide unit-stride layer adds no shift.
    """
    v = np.asarray(centers)
    require(v.shape==(2,3) and np.issubdtype(v.dtype,np.integer) and
            np.all((0<=v)&(v<10000)), 'Invalid box centers')
    matrices = np.repeat(np.eye(4)[None],2,axis=0)
    matrices[:,:3,:3] *= 8
    matrices[:,:3,3] = v - np.array(cells.BOX)//2 + 3.5
    return matrices


def orient(field,centers):
    require(field.shape == (2,*net.GRID) and np.isfinite(field).all(), 'Invalid local activation')
    in_grid = field.copy()
    in_grid[1] = field[1,:,:,::-1]
    coordinates = positions(centers)
    # Verify feature positions using the midpoint of the corresponding
    # 8-voxel interval of the input, including the right-side inverse.
    i,j,k = np.indices(net.GRID)
    for side in (0,1):
        z = 5-k if side else k
        grid = np.stack((i,j,z,np.ones_like(k))).reshape(4,-1)
        points = np.einsum('ij,jk->ik',coordinates[side],grid)
        box = np.array(centers[side]).reshape(3,1,1,1)-np.array([24,32,24]).reshape(3,1,1,1)
        middle = np.stack((8*i+3.5,8*j+3.5,(47-8*k-3.5 if side else 8*k+3.5)))
        require(np.array_equal(points[:3].reshape(3,*net.GRID),box+middle)
                and np.array_equal(in_grid[side,i,j,z],field[side]),
                'Reversed local field or coordinate mismatch')
    return in_grid,coordinates


def shift_reference(x,offset):
    """Independent index implementation, including zero exterior."""
    a,b,c = x.shape[-3:]
    ds,da,dr = offset
    pad = np.pad(x,((0,0),)*(x.ndim-3)+((1,1),)*3)
    return pad[...,1-ds:1-ds+a,1-da:1-da+b,1-dr:1-dr+c]


def assess(models,features,whole,local,ref,centers):
    require(len(models)==len(local)==len(whole)==3 and np.isfinite([*whole,*local,ref]).all()
            and locks.combine(whole,local)==ref, 'Incomplete sealed decision')
    x=torch.from_numpy(features).unsqueeze(0)
    summed = np.zeros((2,*net.GRID),dtype='d')
    bias = 0.
    maxima = dict(gradient=0.,logit=0.,field=0.)
    for state,z in zip(models,local,strict=True):
        q,layer,errors=net.signed(state,x)
        require(q==z,'Single-case signed path changed a logit')
        for key,v in errors.items():
            maxima[key]=max(maxima[key],v)
        summed+=layer/6.
        bias+=state.readout.bias.item()/6.
    signed,affines=orient(summed,centers)
    full=.5*locks.base.value(whole)
    maxima['combined']=abs(float(signed.sum())+bias+full-ref)
    require(maxima['combined']<=2.e-5,'Combined output reconstruction failed')
    shifts=[]
    checks.verify_offsets(net.OFFSETS)
    with torch.no_grad():
        for off in net.OFFSETS:
            y=net.jitter(x,[off])
            require(np.array_equal(y[0].numpy(),shift_reference(features,off)), 'Incorrect spatial shift')
            vec=[m(y).item() for m in models]
            new=locks.combine(whole,vec)
            shifts.append(dict(offset=list(off),members=vec,combined=new))
    return signed,affines,dict(largest=max(abs(r['combined']-ref) for r in shifts),
                flip=any((r['combined']>=0)!=(ref>=0) for r in shifts),
                original=ref,local=local,whole=full,bias=bias,errors=maxima,
                signed=[float(u.sum()) for u in signed],shifts=shifts)


def write_pair(path,fields,affines):
    temp=path.with_suffix('.pending')
    require(not path.is_symlink() and not temp.is_symlink() and path.suffix=='.npz',
            'Expected private local archive')
    if not path.exists():
        with temp.open('wb') as dst:
            np.savez_compressed(dst,fields=fields,grid=affines)
        temp.replace(path)
    with np.load(path,allow_pickle=False) as data:
        require(set(data.files)=={'fields','grid'} and
                np.array_equal(fields,data['fields']) and np.array_equal(affines,data['grid']),
                'Saved local maps changed')
    return digest(path)


def probe(out,i,models,region,x,whole,parts,values):
    require(set(models)==set(parts)==set(cells.ARMS) and set(values)==set(locks.ARMS),
            'Mismatched local map set')
    require(whole==values['V'] and region['i']==i and region['reason'] is None,
            'Incorrect field or full model reference')
    centers=[s['center'] for s in region['sides']]
    detail,fields={},[]
    affines=None
    for k in cells.ARMS:
        signed,grid,item=assess(models[k],cells.representation(x,k),whole,parts[k],
                                  values[locks.JOINT[k]][0],centers)
        require(affines is None or np.array_equal(affines,grid), 'Inconsistent field centers')
        affines=grid
        fields.append(signed)
        detail[k]=item
    path=out/f'{i:03}.npz'
    sha=write_pair(path,np.stack(fields),affines)
    result=dict(i=i,file=sha,arms=detail)
    cache.store(path.with_suffix('.json'),result)
    return result
