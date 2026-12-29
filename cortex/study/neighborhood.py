"""WHV-L13. Three matched contexts on the same complete 32-cubed grid."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d
import torch
from torch import nn
from torch.nn import functional as F

from cortex.study.prepare import require


PLAN = Path(__file__).resolve().parents[2]/'docs/whole-volume/neighborhood-study.md'
ARMS = ('Near', 'Set', 'Labels')
SIDE = 32
CELLS = SIDE**3
SIGNAL = (0, 10, 20)
PARAMETERS = 16*31 + 16*2 + 8*17 + 73


def check_grid(grid):
    require(grid.shape == (10, SIDE, SIDE, SIDE) and grid.dtype == np.float32
            and np.isfinite(grid).all() and np.min(grid[1:]) >= 0
            and np.max(grid[1]) > 0 and np.all(grid[2:].sum(0) <= grid[1]+1.e-5),
            'Bad reduced volume')


def integrate(x, ratios):
    """Keep each cell of the input in exactly one block with weight 1/8."""
    require(x.shape == (10, 64, 64, 64) and x.dtype == np.float32
            and np.isfinite(x).all() and np.min(x[1:]) >= 0
            and np.all(x[2:].sum(0) <= x[1]+1.e-5), 'Invalid source volume')
    blocks = x.reshape(10,SIDE,2,SIDE,2,SIDE,2)
    grid = blocks.mean((2,4,6), dtype='d').astype('f')
    check_grid(grid)
    sums = x.sum((1,2,3),dtype='d')
    reduced = grid.sum((1,2,3),dtype='d')*8
    # Bound roundoff with absolute mass, including signed MRI signal.
    scale = np.abs(x).sum((1,2,3),dtype='d')
    require(np.all(np.abs(reduced-sums) <= 1.e-7*np.maximum(1.,scale))
            and np.shape(ratios)==(8,) and np.isfinite(ratios).all()
            and np.allclose(reduced[2:]/reduced[1], ratios, atol=2.e-7, rtol=1.e-5),
            'Channel mass or frozen fractions changed')
    for axis in range(3):
        other = tuple(j for j in range(3) if j != axis)
        before = x[1].max(other) > 0
        after = grid[1].max(other) > 0
        require(np.array_equal(before.reshape(-1,2).any(1),after), 'Lost a tissue plane')
    return grid


def around(x, local):
    """Sums and squares exclude the current cell. A border never wraps."""
    values = x.astype(np.float64)
    paired = np.concatenate((values, values**2), axis=0)
    if local:
        sums = paired
        for axis in (1,2,3):
            sums = convolve1d(sums, (1.,1.,1.), axis=axis, mode='constant', cval=0.)
        return (sums-paired)/26.
    sums = paired.sum((1,2,3),keepdims=True,dtype='d')
    return (sums-paired)/(CELLS-1)


def features(grid, arm):
    check_grid(grid)
    require(arm in ARMS, 'Unknown context treatment')
    values = np.concatenate((grid, around(grid,arm!='Set')), axis=0)
    if arm == 'Labels':
        values[list(SIGNAL)] = 0.
    result = np.ascontiguousarray(values.reshape(30,CELLS).T, dtype='f')
    require(np.isfinite(result).all(), 'Nonfinite context')
    return result


def pools(grid):
    """All cells, including the empty exterior. Empty tissue channels get zero mass."""
    check_grid(grid)
    tissue = grid[1:].reshape(9,CELLS).astype('d')
    total = tissue.sum(1,keepdims=True)
    p = np.divide(tissue,total,out=np.zeros_like(tissue),where=total>0).astype('f')
    valid = total[:,0]>0
    require(valid[0] and np.allclose(p.sum(1,dtype='d'),valid,rtol=1.e-7,atol=0.),
            'Weights do not integrate correctly')
    return np.ascontiguousarray(p), (~valid).tolist()


def factors(gain, arm):
    """Create the draw on the CPU, including the quadratic effect on the second moment."""
    a = np.asarray(gain,dtype='d')
    require(arm in ARMS and a.ndim==1 and len(a)>0 and np.isfinite(a).all()
            and np.min(a)>=.85 and np.max(a)<=1.15, 'Invalid signal perturbation')
    result = np.ones((len(a),1,30),dtype='f')
    result[:,0,0] = result[:,0,10] = a
    result[:,0,20] = a*a
    if arm=='Labels':
        result[:,:,list(SIGNAL)] = 0.
    return torch.from_numpy(result)


class Correction(nn.Module):
    """The final linear layer starts at zero. No feature crosses participants."""
    def __init__(self):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(30,16), nn.LayerNorm(16,eps=1.e-5),
                                   nn.SiLU(), nn.Linear(16,8), nn.SiLU())
        self.head = nn.Linear(72,1)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.head.weight)
        require(sum(p.numel() for p in self.parameters())==PARAMETERS, 'Wrong architecture')

    def activations(self, x):
        require(x.ndim==3 and x.shape[1:]==(CELLS,30), 'Expected a complete cell grid')
        return self.point(x.reshape(-1,30)).reshape(len(x),CELLS,8)

    def output(self, a, p):
        require(a.ndim==3 and a.shape[1:]==(CELLS,8)
                and p.shape==(len(a),9,CELLS), 'Incompatible activation and pooling grids')
        pooled = torch.bmm(p,a)
        return self.head(pooled.flatten(1)).flatten()

    def forward(self, x, p):
        return self.output(self.activations(x),p)


def objective(model,x,p,offset,target,weight):
    require(offset.shape==target.shape==weight.shape==(len(x),), 'Unmatched training sample')
    delta = model(x,p)
    total = offset + delta
    loss = F.binary_cross_entropy_with_logits(total,target,reduction='none')
    return torch.mean(weight*(loss+.02*delta.square())),total
