"""Frozen ensemble scoring and Grad-CAM for matched classifiers. No training."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cortex.networks import make_model, as_input, score, SPARSE, SEEDS, ARMS
from cortex.geometry import check

TOLERANCE = 1e-6


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


@dataclass
class Explanation:
    probability: float
    threshold: float
    called_ad: bool
    raw: list
    signed: np.ndarray
    components: np.ndarray
    layer: tuple
    error: float

    def target(self, kind='predicted'):
        if kind not in ('AD','CN','predicted'):
            raise ValueError('Unknown target.')
        is_ad = self.called_ad if kind=='predicted' else kind=='AD'
        return np.maximum(self.signed if is_ad else -self.signed,0.)

    def display(self, mask, kind='predicted'):
        raw = self.target(kind)
        check(mask.shape==raw.shape,'Attribution and support differ.')
        positive = raw[mask>0]
        positive = positive[positive>0]
        if not len(positive) or np.ptp(raw[mask>0])<1e-12:
            return None
        upper = float(np.percentile(positive,99.5))
        if not np.isfinite(upper) or upper <= 1e-12:
            return None
        return np.where(mask>0,np.clip(raw/upper,0,1),0).astype('f')


def to_grid(arm, act, gradient, size):
    """Return signed contributions before clipping or per-case scaling.

    Two 2x non-overlapping average pools centre each last-layer feature at
    1.5 + 4*i. PyTorch align_corners=False implements this exact half-cell
    grid. A and N do not interpolate across slices. Unread A planes stay zero.
    """
    z,y,x = size
    if arm in ('D','E'):
        alpha = gradient.mean((2,3,4),keepdim=True)
        cam = (alpha*act).sum(1,keepdim=True)
        return F.interpolate(cam, size=size, mode='trilinear', align_corners=False)[0,0]
    alpha = gradient.mean((-1,-2),keepdim=True)
    plane = (alpha*act).sum(2)[0]
    out = F.interpolate(plane[:,None],(y,x),mode='bilinear',align_corners=False)[:,0]
    if arm=='A':
        sparse = out.new_zeros(size)
        sparse[list(SPARSE)]=out
        return sparse
    if arm=='C':
        if not z==y==x:
            raise ValueError('Expected a common cubic grid.')
        axial, coronal, sagittal = out.split(z)
        return axial + coronal.transpose(0,1) + sagittal.permute(1,2,0)
    return out


class Ensemble:
    def __init__(self, arm, models, calibration, fingerprint='unpackaged'):
        self.arm = arm
        self.models = [net.cpu().eval() for net in models]
        self.fingerprint = fingerprint
        self.slope = float(calibration['slope'])
        self.offset = float(calibration['offset'])
        self.threshold = float(calibration['threshold'])
        check(arm in ARMS and len(self.models)==3 and all(m.arm==arm for m in models),
              'Expected a matched, three-seed ensemble.')
        check(np.isfinite([self.slope,self.offset,self.threshold]).all() and
              self.slope>0 and 0<=self.threshold<=1, 'Invalid calibration.')

    @classmethod
    def load(cls, bundle, expected):
        path = Path(bundle)
        check(path.is_file() and path.stat().st_size < 10_000_000 and sha(path)==expected,
              'Research weights are missing or failed integrity verification.')
        record = torch.load(path,map_location='cpu',weights_only=True)
        check(record['version']=='WHV-P1' and tuple(record['seeds'])==SEEDS,
              'Unsupported research model version.')
        models = []
        for state in record['weights']:
            net=make_model(record['arm'])
            net.load_state_dict(state,strict=True)
            check(all(torch.isfinite(t).all().item() for t in net.state_dict().values()),
                  'Invalid model parameters.')
            models.append(net)
        return cls(record['arm'],models,record['calibration'],expected)

    def _input(self, x):
        batch = torch.as_tensor(x,dtype=torch.float32,device='cpu')
        if batch.ndim==4:
            batch = batch[None]
        check(batch.ndim==5 and batch.shape[1]==(10 if self.arm=='E' else 1)
              and torch.isfinite(batch).all().item(), 'Invalid input features.')
        return batch

    @torch.no_grad()
    def predict(self,x,valid=None):
        batch=self._input(x)
        logits=[m(batch,valid) for m in self.models]
        return score(logits,self.slope,self.offset).numpy(),torch.stack(logits,-1).numpy()

    def explain(self,x,valid=None):
        batch=self._input(x)
        check(len(batch)==1,'Explain one scan at a time.')
        ordinary,reference = self.predict(batch,valid)
        with torch.enable_grad():
            inputs=batch.detach().requires_grad_(True)
            logits,acts=zip(*(m(inputs,valid,capture=True) for m in self.models))
            probability=score(logits,self.slope,self.offset)
            gradients=torch.autograd.grad(probability[0],acts)
            components=torch.stack([to_grid(self.arm,h.detach(),g,batch.shape[-3:])
                                    for h,g in zip(acts,gradients)])
        value=float(probability.detach()[0])
        raw=torch.stack(logits,-1).detach().numpy()
        difference=max(float(np.max(np.abs(raw-reference))),abs(value-float(ordinary[0])))
        check(np.isfinite(value) and np.isfinite(difference) and difference<=TOLERANCE and
              (value>=self.threshold)==(float(ordinary[0])>=self.threshold),
              'Ordinary inference and explanation do not agree.')
        check(torch.isfinite(components).all().item(),'Nonfinite attribution.')
        size=tuple(acts[0].shape[-3:]) if self.arm in ('D','E') else (int(acts[0].shape[1]),*acts[0].shape[-2:])
        return Explanation(value,self.threshold,bool(value>=self.threshold),raw[0].tolist(),
                           components.sum(0).numpy(),components.numpy(),size,difference)
