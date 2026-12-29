"""WHV-T1 frozen whole-volume SFCN features. No source output head.

Independent inference implementation for the published brain-age encoder of
Peng et al. https://doi.org/10.1016/j.media.2020.101871. See transfer.md and
the accompanying upstream license notice. No weights are distributed here.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from cortex import geometry
from cortex.study.prepare import digest,require

RELEASE = '4e56dc1522ac89caadc5c6fc779799ee58c23adc'
WEIGHTS = 'f9197c92486a8dba7fd87bb9f2ecc4f42f7c9628b9150d1b95c8a5ac10721ad3'
NAME = 'run_20190719_00_epoch_best_mae.p'
SIZE = (160,192,160)
FINAL = (5,6,5)
WIDTH = (32,64,128,256,256,64)
PADDING = 8
CANVAS = 182*218*182
RANDOM_SEED = 101


class Encoder(nn.Module):
    """Frozen convolutions with spatially local tiling before early max pools."""
    def __init__(self):
        super().__init__()
        layers = []
        for i,(inputs,outputs) in enumerate(zip((1,)+WIDTH[:-1],WIDTH,strict=True)):
            radius = int(i<5)
            layers.append(nn.Sequential(
                nn.Conv3d(inputs,outputs,kernel_size=2*radius+1,padding=radius),
                nn.BatchNorm3d(outputs),
                nn.MaxPool3d(2) if radius else nn.Identity(),
                nn.ReLU()))
        self.blocks = nn.ModuleList(layers)
        self.requires_grad_(False)
        self.eval()

    @staticmethod
    def tiled(layer,x,stride):
        """A one-voxel halo preserves every kernel. Pool windows never cross a join."""
        require(stride>0 and stride%2==0 and x.shape[2]%2==0,'Unaligned pooling boundary')
        n = x.shape[2]
        padded = F.pad(x,(0,0,0,0,1,1))
        z = []
        for i in range(0,n,stride):
            h = F.conv3d(padded[:,:,i:min(i+stride,n)+2],layer[0].weight,
                         layer[0].bias,padding=(0,1,1))
            z.append(layer[3](layer[2](layer[1](h))))
            del h
        return torch.cat(z,dim=2)

    def forward(self,x,tile=8):
        require(not self.training and x.ndim==5 and x.shape[:2]==(1,1)
                and all(n%32==0 for n in x.shape[2:]) and x.dtype==torch.float32
                and torch.isfinite(x).all(),'Invalid volume or evaluation state')
        for i,layer in enumerate(self.blocks):
            if i<4 and tile:
                x = self.tiled(layer,x,tile)
            else:
                x = layer(x)
        return x


def load(folder):
    path = Path(folder)/NAME
    require(path.is_file() and not path.is_symlink() and path.stat().st_size==11827312 and
            digest(path)==WEIGHTS,'Unverified source network')
    source = torch.load(path,map_location='cpu',weights_only=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(RANDOM_SEED)
        random = Encoder()
        trained = Encoder()
    prefix = 'module.feature_extractor.conv_'
    discard = {'module.classifier.conv_6.weight','module.classifier.conv_6.bias'}
    require(set(k for k in source if not k.startswith(prefix))==discard and
            all(isinstance(t,torch.Tensor) and torch.isfinite(t).all() for t in source.values()),
            'Unexpected source parameters')
    params = {'blocks.'+k[len(prefix):]:v for k,v in source.items() if k.startswith(prefix)}
    expected = trained.state_dict()
    require(set(params)==set(expected) and all(params[k].shape==v.shape and params[k].dtype==v.dtype
            for k,v in expected.items()),'Wrong parameter layout')
    trained.load_state_dict(params,strict=True)
    return {'K':trained,'K0':random}


def projector(mask,affine):
    """Native arrays and world coordinates are z,y,x. Network axes increase L,A,S."""
    geometry.verify(affine)
    require(mask.ndim==3 and mask.dtype==bool and mask.any(),'Missing estimated anatomy')
    box = ndi.find_objects(mask,max_label=1)[0]
    lo = np.array([i.start for i in box])
    spans = [i.stop-i.start for i in box]
    edges = geometry.apply(affine,geometry.bounds(spans)+lo)
    extent = np.ptp(edges,axis=0)
    center = .5*(edges.min(0)+edges.max(0))
    size = np.asarray(SIZE)
    step = extent[::-1]/(size-2*PADDING)
    grid = np.eye(4)
    grid[:3,:3] = np.diag([-step[0],step[1],step[2]])[::-1]
    grid[:3,3] = center-grid[:3,:3]@((size-1)*.5)
    proj = geometry.Projector(mask.shape,affine,grid,SIZE)
    cover = proj.support(mask)
    require(cover['covered']==cover['brain']>0 and cover['margin']>=PADDING-.0001,'Foreground cropped')
    return proj,cover,step


def reduce(mask,p):
    """Integrate an indicator onto 5 × 6 × 5 centers, equivalent to 32-cell averaging."""
    if p.axis:
        field = geometry.apply_orientation(mask,p.orientation)
        for k,n in enumerate(FINAL):
            weights = geometry.overlap(field.shape[k],n,(p.aligned[k,3]+.5)/32-.5,p.aligned[k,k]/32)
            field = geometry.reduce_axis(field,weights,k)
        return field.astype('d')
    return p.push(mask).reshape(5,32,6,32,5,32).mean((1,3,5),dtype='d')


def prepare(raw,labels,affine):
    require(raw.shape==labels.shape and raw.ndim==3 and np.isfinite(raw).all()
            and np.issubdtype(labels.dtype,np.integer) and labels.min()>=0,'Invalid anatomy inputs')
    mask = labels>0
    p,coverage,spacing = projector(mask,affine)
    values = raw[mask].astype('d')
    baseline = min(0.,float(values.min()))
    ceiling = float(np.percentile(values,99.9))
    require(ceiling>baseline and np.ptp(values)>0,'No tissue signal')
    signal = np.where(mask,np.minimum(raw,ceiling)-baseline,0.).astype('f')
    image = p.push(signal)
    total = float(image.sum(dtype='d'))
    expected = float(signal.sum(dtype='d')*p.ratio)
    require(total>0 and np.isclose(total,expected,rtol=1e-5),'Lost integrated signal')
    image /= total/CANVAS
    occ = p.push(mask)
    mass = float(occ.sum(dtype='d'))
    n = int(mask.sum())
    require(np.isclose(mass,n*p.ratio,rtol=1e-5) and np.isfinite(image).all() and image.min()>=0,
            'Tissue mass or intensity invalid')
    parts = []
    for region in geometry.REGIONS:
        flag = labels==region[0]
        for i in region[1:]:
            flag |= labels==i
        channel = reduce(flag,p)*(np.prod(SIZE)/mass)
        require(abs(float(channel.mean())-flag.sum()/n)<1e-6,'Incorrect volume fraction')
        parts.append(channel)
    fields = np.stack(parts)
    require(fields.shape==(8,*FINAL) and np.isfinite(fields).all(),'Wrong anatomical features')
    return dict(image=image,tissues=fields,mask=occ>.1,coverage=coverage,
                grid=p.grid,spacing=spacing.tolist(),relative_mass_error=float(abs(mass/(n*p.ratio)-1.)))


@torch.no_grad()
def encode(data,models):
    image = data['image']
    require(image.shape==SIZE and image.dtype==np.float32 and set(models)=={'K','K0'},'Invalid encoding inputs')
    batch = torch.from_numpy(image)[None,None]
    fields = {k:m(batch)[0].detach().numpy() for k,m in models.items()}
    require(all(v.shape==(64,*FINAL) and np.isfinite(v).all() and v.min()>=0 and v.max()>0
                for v in fields.values()),'Invalid feature volume')
    return {**fields,'tissues':data['tissues'],'grid':data['grid'],'mask':data['mask']}
