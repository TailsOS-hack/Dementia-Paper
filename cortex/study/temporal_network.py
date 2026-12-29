"""WHV-L11. One score for two reflected local tissue fields.

The research combination uses a separate, fixed whole-brain V output.
A local logit is never a substitute when the whole-brain path fails.
"""
from __future__ import annotations

import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F

from cortex.study import temporal_cells as cells
from cortex.study.prepare import require


CHANNELS = 24
GRID = (6, 8, 6)
OFFSETS = tuple(tuple(d if a == j else 0 for j in range(3))
                for a, d in itertools.product(range(3), (-1, 1)))


def ranges(delta):
    """Positive shifts move tissue to increasing array coordinates."""
    require(len(delta) == 3 and all(type(d) is int and abs(d) <= 1 for d in delta),
            'Unsupported field shift')
    src = tuple(slice(max(-d, 0), size-max(d, 0)) for d, size in zip(delta,cells.FINE,strict=True))
    dst = tuple(slice(max(d, 0), size-max(-d, 0)) for d, size in zip(delta,cells.FINE,strict=True))
    return (slice(None),slice(None),*src), (slice(None),slice(None),*dst)


def jitter(x, steps):
    require(x.ndim == 6 and tuple(x.shape[1:]) == cells.SHAPE and 0 < len(x) == len(steps),
            'Paired fields or offsets missing')
    output = torch.zeros_like(x)
    for i, shift in enumerate(steps):
        src, dst = ranges(shift)
        output[i][dst].copy_(x[i][src])
    return output


class Bilateral(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(8,12,4,stride=2,padding=1,bias=False),
            nn.GroupNorm(4,12), nn.SiLU(),
            nn.Conv3d(12,24,4,stride=2,padding=1,bias=False),
            nn.GroupNorm(4,24), nn.SiLU(),
            nn.Conv3d(24,24,3,stride=1,padding=1,bias=False),
            nn.GroupNorm(4,24), nn.SiLU(),
        )
        self.readout = nn.Linear(CHANNELS, 1)

    def read(self, layers, keep=None):
        require(layers.ndim == 6 and tuple(layers.shape[1:]) == (2, CHANNELS, *GRID),
                'Incorrect last-layer shape')
        pooled = layers.mean(dim=(1,3,4,5))
        if self.training:
            # Bernoulli mask supplied from the paired CPU random stream.
            require(keep is not None and keep.shape == pooled.shape and keep.dtype == torch.bool,
                    'A training dropout mask is required')
            pooled = pooled * keep / .8
        else:
            require(keep is None, 'No dropout at assessment')
        return self.readout(pooled).squeeze(-1)

    def forward(self,x,*,keep=None,capture=False):
        require(x.ndim == 6 and tuple(x.shape[1:]) == cells.SHAPE and len(x)>0,
                'Both anatomical fields required')
        layers = self.encoder(x.flatten(0,1)).reshape(len(x),2,CHANNELS,*GRID)
        out = self.read(layers, keep)
        return (out,layers) if capture else out


def objective(model,x,y,weight,keep):
    require(y.shape == weight.shape == (len(x),), 'Expected a single loss per subject')
    logits = model(x,keep=keep)
    loss = F.binary_cross_entropy_with_logits(logits, y, weight=weight, reduction='mean')
    return loss,logits


def signed(model,x):
    """Return the signed logit contribution in box order, without rectification.

    Both sides share the same readout. Each voxel contributes one term after
    summing feature channels. Neither the bias nor the full-volume V output
    belongs in a local field.
    """
    require(not model.training and x.shape == (1,*cells.SHAPE) and x.device.type == 'cpu',
            'Only single, paired CPU assessment')
    with torch.enable_grad():
        score,layers = model(x,capture=True)
        gradient, = torch.autograd.grad(score.sum(),layers)
    denominator = 2*math.prod(GRID)
    w = model.readout.weight.detach().double().reshape(1,1,-1,1,1,1)
    derivative = (gradient.double()-w/denominator).abs().max().item()
    direct = (layers.detach().double()*w).sum(dim=2)/denominator
    cam = (layers.detach().double()*gradient.double().mean((3,4,5),keepdim=True)).sum(2)
    residual = abs(direct.sum().item()+model.readout.bias.item()-score.item())
    map_error = (cam-direct).abs().max().item()
    require(math.isfinite(score.item()) and derivative<=1.e-8 and residual<=2.e-5
            and map_error<=1.e-7, 'Spatial sum, gradient or contribution mismatch')
    return score.item(),direct[0].numpy(),dict(gradient=derivative,logit=residual,field=map_error)
