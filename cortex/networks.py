"""WHV-P1 classifiers. One binary logit for each complete participant tensor."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

ARMS = ('A', 'B', 'C', 'D', 'N', 'E')
SPARSE = (15, 19, 23, 27, 31, 35, 39, 43, 47)
SEEDS = (101, 307, 809)
FOLD_SEED = 28012
EPOCHS = 36
WIDTH = 20


def block(d, a, b):
    conv = nn.Conv2d if d == 2 else nn.Conv3d
    return nn.Sequential(conv(a,b,3,padding=1,bias=False), nn.GroupNorm(4,b), nn.SiLU())


class Encoder(nn.Module):
    """Two aligned 2x reduction steps. Last grid centres are 1.5 + 4*i."""
    def __init__(self, d, channels):
        super().__init__()
        pool = nn.AvgPool2d if d == 2 else nn.AvgPool3d
        self.body = nn.Sequential(pool(2), block(d,channels,8), pool(2),
                                  block(d,8,16), block(d,16,WIDTH))
        self.refine = block(d,WIDTH,WIDTH)

    def forward(self, x):
        h = self.body(x)
        return h + self.refine(h)


class Planar(nn.Module):
    """One shared encoder for A, B, C, N. Chunking preserves global pooling."""
    def __init__(self, arm):
        super().__init__()
        if arm not in ('A','B','C','N'):
            raise ValueError('Unknown planar configuration.')
        self.arm = arm
        self.encoder = Encoder(2,1)
        self.fc = nn.Linear(WIDTH,1)

    def forward(self, x, valid=None, *, capture=False, chunk=0):
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError('Expected B,1,Z,Y,X.')
        planes = x[:,0]
        if self.arm == 'A':
            planes = planes[:, SPARSE]
        elif self.arm == 'C':
            planes = torch.cat((planes, planes.transpose(1,2), planes.permute(0,3,1,2)), 1)
        n, depth, h, w = planes.shape
        images = planes.reshape(n*depth,1,h,w)
        if chunk:
            feats = torch.cat([self.encoder(z) for z in images.split(chunk)],0)
        else:
            feats = self.encoder(images)
        spatial = feats.reshape(n,depth,WIDTH,*feats.shape[-2:])
        mean = spatial.mean(dim=(-1,-2))
        if valid is not None:
            if valid.shape != mean.shape[:2] or self.arm != 'N':
                raise ValueError('Only native stacks accept a padding mask.')
            pooled = (mean * valid.unsqueeze(-1)).sum(1) / valid.sum(1,keepdim=True).clamp_min(1.)
        else:
            pooled = mean.mean(1)
        result = self.fc(pooled).squeeze(-1)
        return (result,spatial) if capture else result


class Spatial(nn.Module):
    """D learns from T1. E also receives eight segmented tissue channels.

    The second readout in E uses the spatial integrals of tissue occupancy,
    normalized by estimated intracranial volume, then training-fold moments.
    Both readouts contribute to the same differentiable feature tensor.
    """
    def __init__(self, arm):
        super().__init__()
        if arm not in ('D','E'):
            raise ValueError('Unknown 3D configuration.')
        self.arm = arm
        self.encoder = Encoder(3,1 if arm=='D' else 10)
        self.fc = nn.Linear(WIDTH,1)
        if arm=='E':
            self.register_buffer('centre',torch.zeros(8))
            self.register_buffer('spread',torch.ones(8))
            self.regional = nn.Linear(8,1,bias=False)
            nn.init.zeros_(self.regional.weight)

    def fit_scaling(self, ratio):
        if self.arm=='E':
            with torch.no_grad():
                self.centre.copy_(ratio.mean(0))
                self.spread.copy_(ratio.std(0,unbiased=False).clamp_min(.0001))

    def forward(self, x, valid=None, *, capture=False, chunk=0):
        if valid is not None:
            raise ValueError('Unexpected slice mask for 3D network.')
        spatial = self.encoder(x)
        if self.arm=='E':
            fractions = F.avg_pool3d(x[:,2:],4) / x[:,1:2].mean((2,3,4),keepdim=True).clamp_min(.01)
            spatial = torch.cat((spatial,fractions),1)
        pooled = spatial.mean((2,3,4))
        logit = self.fc(pooled[:,:WIDTH]).squeeze(-1)
        if self.arm=='E':
            normalized = (pooled[:,WIDTH:]-self.centre) / self.spread
            logit = logit + self.regional(normalized).squeeze(-1)
        return (logit,spatial) if capture else logit


def make_model(arm):
    return Spatial(arm) if arm in ('D','E') else Planar(arm)


def as_input(arm, x):
    return x if arm == 'E' else x[:,:1]


def score(logits, slope, offset):
    return torch.sigmoid(torch.stack(logits).mean(0)*slope + offset)
