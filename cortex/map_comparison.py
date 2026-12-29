"""Local sensitivity of one displayed map to alternative internal references.

Derive the fields analytically for the specific WHV-P1 E head. The primary
classification and original autograd explanation always remain authoritative.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import torch
from torch.nn import functional as F

from cortex import inference, networks
from cortex.geometry import check

EPS = 1e-12


def tenth(field):
    x = np.asarray(field,dtype='d')
    check(x.ndim==1 and x.size and np.isfinite(x).all(),'Invalid map values.')
    k = int(np.ceil(len(x)*.1))
    if np.ptp(x)<=EPS or (x>EPS).sum()<k or k==len(x):
        return None
    mask = np.zeros(len(x),dtype=bool)
    mask[np.argsort(-x,kind='stable')[:k]] = True
    return mask


def metrics(original,foreground,tissue,changes):
    """Predicted-class comparisons on the original model foreground, before display."""
    check(original.ndim==1 and original.shape==foreground.shape==tissue.shape and
          changes.shape==(8,original.size) and np.isfinite(changes).all() and
          original.size>1 and np.isfinite(tissue).all() and np.isfinite(foreground).all() and
          np.max(np.abs(foreground+changes.sum(0)-tissue))<=1e-9,'Map comparison failed.')
    top = tenth(original)
    def overlap(field):
        other = tenth(field)
        if top is None or other is None:
            return None
        return float(np.count_nonzero(top & other)/np.count_nonzero(top))
    row = dict(foreground=overlap(foreground),tissue=overlap(tissue),
               reversible=None,wide=None)
    if top is not None:
        b,d = foreground[top],changes[:,top]
        lo = b+np.minimum(d,0.).sum(0)
        hi = b+np.maximum(d,0.).sum(0)
        def fraction(eps):
            return float(np.mean((lo < -eps) & (hi > eps)))
        row.update(reversible=fraction(EPS),wide=fraction(max(EPS,.01*float(abs(original).max()))))
    return row


@torch.no_grad()
def compare(net,x,explanation):
    """Evaluate terminal fields in double precision without altering weights or inputs."""
    check(net.arm=='E' and len(net.models)==3 and all(not m.training for m in net.models),
          'Requires a frozen E ensemble.')
    batch = net._input(x)
    check(batch.shape[0]==1 and not any(n%4 for n in batch.shape[2:]) and
          explanation.signed.shape==tuple(batch.shape[2:]) and
          tuple(n//4 for n in batch.shape[2:])==tuple(explanation.layer) and
          explanation.threshold==net.threshold,'Map geometry or threshold changed.')
    grid = batch.shape[2:]
    mask = (batch[0,1]>.1).numpy()
    occ = F.avg_pool3d(batch[:,1:2].double(),4)
    check(occ.min()>=0 and occ.mean()>0 and mask.sum()>1,'Empty model foreground.')
    common = occ/occ.mean()
    logits,original,background,tissues,delta = [],[],[],[],[]
    width = networks.WIDTH
    for model in net.models:
        raw,h = model(batch,capture=True)
        h = h.detach().double()
        maps = h[:,width:]
        means = model.centre.double().view(1,8,1,1,1)
        w = (model.regional.weight.double()/model.spread.double()).view(1,8,1,1,1)
        check(maps.shape==(1,8,*occ.shape[2:]) and maps.min()>=0,'Invalid tissue field.')
        average = maps.mean((2,3,4),keepdim=True)
        local = torch.where(average>EPS,maps/average.clamp_min(EPS),common)
        check((local.mean((2,3,4))-1).abs().max()<=1e-12,'Missing reference mass.')
        spatial = (h[:,:width]*model.fc.weight.double().view(1,width,1,1,1)).sum(1,keepdim=True)
        uncentered = spatial+(maps*w).sum(1,keepdim=True)
        front = spatial+((maps-means*common)*w).sum(1,keepdim=True)
        tissue = spatial+((maps-means*local)*w).sum(1,keepdim=True)
        bias = model.fc.bias.double()[0]
        logit = uncentered.mean()-(means*w).sum()+bias
        check(abs(float(logit)-float(raw[0]))<=1e-5 and
              max(abs(float(v.mean()+bias-logit)) for v in (front,tissue))<=1e-9,
              'Centering changed a class score.')
        logits.append(logit.reshape(1))
        original.append(uncentered)
        background.append(front)
        tissues.append(tissue)
        delta.append(means*(common-local)*w)
    p = float(networks.score(logits,net.slope,net.offset)[0])
    check(0.<p<1. and abs(p-explanation.probability)<=inference.TOLERANCE and
          (p>=net.threshold)==explanation.called_ad and
          np.shape(explanation.raw)==(3,) and
          np.max(abs(torch.cat(logits).numpy()-explanation.raw))<=1e-5,
          'Unstable attribution score.')
    factor = p*(1.-p)*net.slope/(len(logits)*occ.numel())
    def lift(parts):
        field = F.interpolate(sum(parts)*factor,size=grid,mode='trilinear',align_corners=False)
        check(torch.isfinite(field).all(),'Nonfinite map.')
        return field[0].numpy()
    base,front,tissue = [lift(parts)[0] for parts in (original,background,tissues)]
    shift = lift(delta)
    check(np.max(abs(base-explanation.signed))<=inference.TOLERANCE and
          np.max(abs(front+shift.sum(0)-tissue))<=1e-9,
          'Map replay failed.')
    sign = 1. if explanation.called_ad else -1.
    stats = metrics(sign*base[mask],sign*front[mask],sign*tissue[mask],sign*shift[:,mask])
    return stats,dict(foreground=front,tissue=tissue)


def alternatives(net,case,structures,explanation,mask):
    """Project only usable positive maps to the same physical scan geometry."""
    stats,fields = compare(net,case.features,explanation)
    views = []
    for key,field in fields.items():
        alt = replace(explanation,signed=field)
        positive = alt.target()
        scaled = alt.display(mask)
        if scaled is None:
            continue
        raw = structures.to_display(positive,case).copy()
        view = structures.to_display(scaled,case).copy()
        check(raw.shape==view.shape==structures.labels.shape and np.isfinite(raw).all() and
              np.isfinite(view).all(),'Map resampling failed.')
        raw[structures.labels==0]=0
        view[structures.labels==0]=0
        layer = np.rint(np.clip(view,0,1)*255).astype('u1')
        if raw.max()<=EPS or not layer.any():
            continue
        info = dict(key=key,overlap=stats[key],
                    outside=float(positive[~mask].sum()/positive.sum()),
                    positiveFraction=float(np.mean(positive[mask]>EPS)),
                    peak=[int(i) for i in np.unravel_index(raw.argmax(),raw.shape)])
        views.append((info,layer,raw))
    return dict(reversible=stats['reversible'],wide=stats['wide'],views=views)
