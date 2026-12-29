"""Image-only quality features for approximately isotropic 3D T1 images.

This experimental adjunct measures local roughness and edge sharpness. The
central block summaries are independent of any diagnostic model or label.
No assumption is made about etiology or motion causing a quality failure.
"""
from __future__ import annotations
import numpy as np

CUBE = 128
BLOCK = 16
FEATURES = ('edge','spread','relative_spread','mean','rms1','rms2','rms4',
            'sharpness','curvature','edge_concentration','tail','anisotropy',
            'anisotropy4','curvature_direction','roughness','laplacian')
NAMES = [f'{k}_q{q}' for q in (25,50,75) for k in FEATURES]
REFERENCE = NAMES.index('edge_q50')


def mean(v):
    return v.mean(axis=(1,2,3),dtype='d')


def root_mean_square(v):
    return np.sqrt(mean(v*v))


def energy_at(patches,k,axis):
    a,b = [slice(None)]*4, [slice(None)]*4
    a[axis], b[axis] = slice(k,None),slice(None,-k)
    return root_mean_square(patches[tuple(a)]-patches[tuple(b)])


def calculate(image, spacing):
    size = np.asarray(spacing, dtype=float)
    if (image.ndim!=3 or min(image.shape)<CUBE or size.shape!=(3,) or
            not np.isfinite(size).all() or size.min()<.8 or size.max()>1.2 or
            not np.isfinite(image).all()):
        raise ValueError('Unsupported quality input')
    region = tuple(slice((n-CUBE)//2,(n-CUBE)//2+CUBE) for n in image.shape)
    crop = np.asarray(image[region],dtype='f')
    lo,hi = np.percentile(crop,[.5,99.5])
    if hi-lo <= 1e-8:
        raise ValueError('Insufficient contrast for quality scoring')
    crop = np.clip((crop-np.float32(lo))/np.float32(hi-lo),0,1)
    count = CUBE//BLOCK
    t = crop.reshape((count,BLOCK)*3).transpose(0,2,4,1,3,5)
    patches = t.reshape(-1,BLOCK,BLOCK,BLOCK)
    level = mean(patches)
    sd = patches.std(axis=(1,2,3),dtype='d')
    keep = (level>.19) & (sd>.015) & (mean(patches>.06)>.90)
    if keep.sum()<40:
        raise ValueError('Too few foreground blocks for quality checks')
    a = patches[keep]
    mu = level[keep]
    sigma = sd[keep]
    first = np.stack([energy_at(a,1,i) for i in (1,2,3)])
    second = np.stack([energy_at(a,2,i) for i in (1,2,3)])
    fourth = np.stack([energy_at(a,4,i) for i in (1,2,3)])
    rms1, rms2, rms4 = (q.mean(0) for q in (first,second,fourth))
    gradients = [np.diff(a,axis=i) for i in (1,2,3)]
    edge = np.mean([mean(np.abs(v)) for v in gradients],axis=0)
    tail = np.mean([np.sqrt(root_mean_square(v*v)) for v in gradients],axis=0)
    curves = [np.diff(v,axis=k) for k,v in enumerate(gradients,1)]
    energy = np.stack([root_mean_square(d) for d in curves])
    curvature = energy.mean(0)
    laplace = curves[0][:,:,:,1:-1][:,:,1:-1,:]+curves[1][:,1:-1,:,1:-1]+curves[2][:,1:-1,1:-1,:]
    small = .0001
    measures = np.stack((edge,sigma,sigma/mu,mu,rms1,rms2,rms4,rms1/(small+rms4),
                         curvature/(small+rms1),rms1/(small+edge),tail/(small+rms1),
                         np.ptp(first,axis=0)/(small+rms1),np.ptp(fourth,axis=0)/(small+rms4),
                         np.ptp(energy,axis=0)/(small+curvature),rms1/(small+sigma),
                         root_mean_square(laplace)/(small+sigma)),axis=1)
    result = np.quantile(measures,[.25,.50,.75],axis=0).reshape(-1)
    if result.shape!=(len(NAMES),) or not np.isfinite(result).all():
        raise ValueError('Invalid quality measurements')
    return result


def score(row, model):
    """An image-quality index, not a probability of image adequacy."""
    idx = model['columns']
    x = np.atleast_2d(np.asarray(row,dtype='d'))
    if x.shape[1]!=len(NAMES) or not np.isfinite(x).all():
        raise ValueError('Invalid quality features')
    scaled = np.clip((x[:,idx]-model['center'])/model['scale'],-5,5)
    z = np.einsum('ij,j->i',scaled,model['weights'][:-1])+model['weights'][-1]
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite quality prediction')
    return np.exp(-np.logaddexp(0.,-z))
