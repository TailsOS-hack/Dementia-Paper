"""WHV-I1. Two models with the same bounded anatomical readout.

The letter E is retained only for input compatibility with the historical
inference wrapper. Distinct model kinds, training records and locks are
required. These checkpoints cannot be loaded by the end-user application.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from scipy.special import expit

from cortex import networks
from cortex.study.prepare import require

KINDS = ('I','J')
TERMS = ('hippocampus','amygdala','cortex','lateral_ventricle','temporal_ratio')


def measurements(fractions):
    """Positive direction assigned to lower tissue or higher ventricular fractions."""
    require(fractions.ndim==2 and fractions.shape[1]==8,'Expected eight tissue fractions')
    cortex,_,lateral,hippo,horn,amygdala,_,_ = fractions.unbind(dim=1)
    ratio = horn / (hippo+horn).clamp_min(.000001)
    return torch.stack((-hippo,-amygdala,-cortex,lateral,ratio),dim=1)


class Constrained(nn.Module):
    def __init__(self,kind):
        super().__init__()
        require(kind in KINDS,'Unspecified anatomical model')
        self.kind = kind
        self.arm = 'E'
        initial = networks.make_model('E')
        if kind=='I':
            self.encoder,self.fc = initial.encoder,initial.fc
        else:
            # Initialize the single bias identically to its matched I model.
            self.intercept = nn.Parameter(initial.fc.bias.detach().clone())
        self.register_buffer('centre',torch.zeros(len(TERMS)))
        self.register_buffer('spread',torch.ones(len(TERMS)))
        self.regional = nn.Linear(len(TERMS),1,bias=False)
        nn.init.zeros_(self.regional.weight)

    @torch.no_grad()
    def fit_scaling(self,ratio):
        features = measurements(ratio)
        require(len(ratio)>1 and torch.isfinite(features).all(),'Invalid scaling rows')
        self.centre.copy_(features.mean(0))
        self.spread.copy_(features.std(0,unbiased=False).clamp_min(.0001))

    @torch.no_grad()
    def project(self):
        self.regional.weight.clamp_min_(0.)

    def standardized(self,ratio):
        return 2.*torch.tanh((measurements(ratio)-self.centre)/self.spread/2.)

    def forward(self,x,valid=None,*,capture=False,chunk=0):
        require(valid is None and x.ndim==5 and x.shape[1]==10,'Wrong anatomical input')
        occupancy = F.avg_pool3d(x[:,2:],4)/x[:,1:2].mean((2,3,4),keepdim=True).clamp_min(.01)
        acts = torch.cat((self.encoder(x),occupancy),1) if self.kind=='I' else occupancy
        pooled = acts.mean((2,3,4))
        value = self.regional(self.standardized(pooled[:,-8:])).squeeze(-1)
        if self.kind=='I':
            value = value+self.fc(pooled[:,:networks.WIDTH]).squeeze(-1)
        else:
            value = value+self.intercept
        return (value,acts) if capture else value


@torch.no_grad()
def readout(net,x,score):
    data = net._input(x)
    values = []
    for member in net.models:
        require(isinstance(member,Constrained) and torch.all(member.regional.weight>=0),
                'Wrong architecture or directional coefficient')
        logit,activation = member(data,capture=True)
        pooled = activation.mean((2,3,4))
        regional = member.standardized(pooled[:,-8:])*member.regional.weight
        # Keep the fitted intercept when disabling the learned spatial variation.
        if member.kind=='I':
            bias = member.fc.bias.item()
            spatial = F.linear(pooled[:,:networks.WIDTH],member.fc.weight).item()
        else:
            bias = member.intercept.item()
            spatial = 0.
        v = [bias,spatial,*regional[0].tolist()]
        require(abs(math.fsum(v)-logit.item())<.0001,'Raw terms failed to add')
        values.append(v)
    combined = net.slope*np.mean(values,axis=0)
    total = net.offset+math.fsum(combined)
    p = float(expit(total))
    require(abs(p-score)<=1e-6 and (p>=net.threshold)==(score>=net.threshold),
            'Terms do not reproduce score')
    return dict(replay=abs(p-score),bias=float(combined[0]+net.offset),
                spatial=float(combined[1]),terms=dict(zip(TERMS,combined[2:].tolist(),strict=True)),
                without_spatial=float(expit(total-combined[1])))
