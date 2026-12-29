"""WHV-L1. Shared planar encoders and full-volume models with a common score path."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from cortex import networks
from cortex.study import structure
from cortex.study.prepare import require


ARMS=('A','B','E','V')
SEEDS=networks.SEEDS
EPOCHS=36
BATCH=8
WIDTH=networks.WIDTH


def mean2(x):
    """2x2x2 averaging for the training device, without a 3D pooling kernel."""
    n,c,z,y,w=x.shape
    require(z%2==y%2==w%2==0,'Even axes required')
    return x.reshape(n,c,z//2,2,y//2,2,w//2,2).mean(dim=(3,5,7))


def focus(fractions):
    """Normalize each person's combined hippocampus, inferior horn and amygdala."""
    require(fractions.ndim==5 and fractions.shape[1]==8,'Expected eight regional fields')
    area=fractions[:,3:6].sum(dim=1,keepdim=True)
    return area/area.mean(dim=(2,3,4),keepdim=True).clamp_min(1.e-8)


class Spatial(networks.Spatial):
    """E uses the original forward pass for scoring. V uses the same physical grid.

    'arm' indicates the input layout for the Grad-CAM engine. 'kind' distinguishes
    the actual architecture, and the fit format cannot load as WHV-P1.
    """
    def __init__(self,kind):
        require(kind in ('E','V'),'Unsupported spatial model')
        super().__init__('E')
        self.kind=kind
        if kind=='V':
            self.fc=nn.Linear(WIDTH*2,1)
            self.centre=torch.zeros(5)
            self.spread=torch.ones(5)
            self.regional=nn.Linear(5,1,bias=False)
            nn.init.zeros_(self.regional.weight)

    @torch.no_grad()
    def fit_scaling(self,ratios):
        require(ratios.ndim==2 and ratios.shape[1]==8 and len(ratios)>=2
                and torch.isfinite(ratios).all(),'Invalid scaling')
        terms=structure.measurements(ratios) if self.kind=='V' else ratios
        self.centre.copy_(terms.mean(0))
        self.spread.copy_(terms.std(0,unbiased=False).clamp_min(.0001))

    @torch.no_grad()
    def project(self):
        if self.kind=='V':
            self.regional.weight.clamp_min_(0.)

    def terms(self,fractions):
        if self.kind=='V':
            z=(structure.measurements(fractions)-self.centre)/self.spread
            return 2.*torch.tanh(z/2.)
        return (fractions-self.centre)/self.spread

    def fields(self,z,regional):
        if self.kind=='V':
            return torch.cat((z,z*focus(regional),regional),dim=1)
        return torch.cat((z,regional),dim=1)

    def read(self,activation):
        pooled=activation.mean((2,3,4))
        local=self.fc(pooled[:,:-8]).squeeze(-1)
        anatomical=self.regional(self.terms(pooled[:,-8:])).squeeze(-1)
        return local+anatomical,local

    def reduced(self,x):
        """Training only. The first fixed average has already been evaluated."""
        require(x.ndim==5 and x.shape[1:]==(10,32,32,32),'Unexpected pre-averaged shape')
        body=self.encoder.body
        h=body[1](x)
        h=body[4](body[3](mean2(h)))
        z=h+self.encoder.refine(h)
        denominator=x[:,1:2].mean((2,3,4),keepdim=True).clamp_min(.01)
        r=mean2(x[:,2:])/denominator
        return self.read(self.fields(z,r))

    def forward(self,x,valid=None,*,capture=False,chunk=0):
        require(x.ndim==5 and x.shape[1:]==(10,64,64,64) and valid is None,'Bad spatial input')
        if self.kind=='E':
            return super().forward(x,capture=capture)
        denominator=x[:,1:2].mean((2,3,4),keepdim=True).clamp_min(.01)
        regional=F.avg_pool3d(x[:,2:],4)/denominator
        activation=self.fields(self.encoder(x),regional)
        output,_=self.read(activation)
        return (output,activation) if capture else output


def model(kind):
    require(kind in ARMS,'Unrecognized L1 architecture')
    if kind in ('A','B'):
        m=networks.make_model(kind)
        m.kind=kind
        return m
    return Spatial(kind)


def reduce_input(x,kind):
    require(kind in ARMS and x.ndim==5 and x.shape[1:]==(10,64,64,64),'Incorrect source dimensions')
    if kind in ('A','B'):
        return x[:,:1].contiguous()
    return F.avg_pool3d(x,2)


def spatial_augmentation(x,args,kind):
    """Identical draws within each matched comparison. Wrap only the zero padding."""
    limit=2 if kind in ('A','B') else 1
    sides=64 if limit==2 else 32
    require(kind in ARMS and x.shape[1:]==((1 if limit==2 else 10),sides,sides,sides)
            and args.shape==(len(x),9),'Incorrect training layout')
    changes=[]
    for row,u in zip(x,args.tolist(),strict=True):
        z=row.flip(-1) if u[0]<.5 else row
        delta=[int(q*(2*limit+1))-limit for q in u[1:4]]
        changes.append(torch.roll(z,delta,(-3,-2,-1)))
    return torch.stack(changes)


def augment(x,kind,generator):
    """On CPU, same local generator and same intensity stream for each member."""
    args=torch.rand((len(x),9),generator=generator)
    result=spatial_augmentation(x,args,kind)
    image=result[:,0]
    active=image!=0
    lateral=torch.linspace(-1,1,image.shape[-1])
    gain,bias,offset,sigma,mix=args[:,4:].T[:,:,None,None,None]
    image.mul_(1+(gain-.5)*.24+(bias-.5)*.22*lateral)
    noise=torch.randn(image.shape,generator=generator)
    image.add_((noise*sigma*.035+(offset-.5)*.12)*active)
    blurred=(image.roll(1,-1)+image.roll(-1,-1)+image.roll(1,-2)+image.roll(-1,-2))*.25
    image.add_((blurred-image)*(mix*.32))
    return result


def objective(m,x,y,weight):
    if m.kind in ('E','V'):
        value,local=m.reduced(x)
    else:
        value=m(x)
        local=None
    term=F.binary_cross_entropy_with_logits(value,y,weight=weight)
    if m.kind=='V':
        term=term+.25*F.binary_cross_entropy_with_logits(local,y,weight=weight)
    return term,value
