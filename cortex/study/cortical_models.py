"""WHV-L18. Paired whole-volume networks and a spatially explicit sixth term."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from cortex.study import center_networks as nets, center_sampling as sample, structure
from cortex.study.prepare import require


ARMS = ('Matched', 'Temporal')
CONTROLS = ('J', 'Blank', 'JTemporal', 'Comparison', 'Assignment')
TERMS = ('temporal','comparison','assignment')
WIDTH = 2*nets.WIDTH


def measures(row, arm):
    require(arm in CONTROLS and row['accepted'], 'No regional model or ineligible input')
    shape = sample.shape_terms([row['ratios']])[0].tolist()
    if arm == 'J':
        return shape
    if arm == 'Blank':
        return shape+[0.]
    return shape+[-row['cortical'][CONTROLS.index(arm)-2]]


def fit_controls(rows):
    controls = {}
    for mask in sample.SPLITS:
        ids = sample.partition(rows,mask)
        y, centers, ages = sample.parameters(rows,ids)
        weights = sample.weight(y,centers,ages,True)
        models = {k:sample.fit([measures(rows[i],k) for i in ids], y,weights,'J') for k in CONTROLS}
        controls[str(mask)] = dict(indices=ids.tolist(), effective=sample.effective(weights),
                                  models=models)
    return controls


class Cortical(nets.Spatial):
    """The image encoder, pooled focus and five terms come from V.

    Batch training uses the exact share conserved by pooling and augmentation.
    Explicit spatial inference always requires the new field, even in Matched.
    """
    def __init__(self, choice):
        require(choice in ARMS,'Unknown paired architecture')
        super().__init__('V')
        self.choice = choice
        self.centre = torch.zeros(6)
        self.spread = torch.ones(6)
        self.regional = nn.Linear(6,1,bias=False)
        nn.init.zeros_(self.regional.weight)

    def anatomy(self, fractions, share):
        extra = -share if self.choice == 'Temporal' else torch.zeros_like(share)
        return torch.cat((structure.measurements(fractions),extra),1)

    @torch.no_grad()
    def fit_scaling(self, ratios, share):
        require(ratios.shape == (len(share),8) and share.shape == (len(ratios),1) and
                len(share) > 1 and torch.isfinite(ratios).all() and
                ((share>0)&(share<1)).all(), 'Invalid paired training measurement')
        terms = self.anatomy(ratios,share)
        self.centre.copy_(terms.mean(0))
        self.spread.copy_(terms.std(0,unbiased=False).clamp_min(.0001))

    def terms(self, fractions, share):
        raw = self.anatomy(fractions,share)
        return 2.*torch.tanh((raw-self.centre)/self.spread/2.)

    def read_pooled(self, pooled, share, neutral=False):
        require(pooled.shape == (len(share),WIDTH+8) and share.shape == (len(pooled),1),
                'Different regional summary')
        local = self.fc(pooled[:,:WIDTH]).squeeze(1)
        z = self.terms(pooled[:,WIDTH:],share)
        if neutral:
            z = torch.cat((z[:,:-1],torch.zeros_like(z[:,-1:])),1)
        return local+self.regional(z).squeeze(1), local

    def read(self, activation, neutral=False):
        require(activation.ndim==5 and activation.shape[1:]==(WIDTH+9,16,16,16),
                'Missing spatial activation')
        pooled = activation.mean((2,3,4))
        return self.read_pooled(pooled[:,:-1],pooled[:,-1:],neutral)

    def reduced(self, pair):
        x, share = pair
        require(x.shape[1:]==(10,32,32,32), 'Training requires the first average')
        body = self.encoder.body
        h = body[1](x)
        h = body[4](body[3](nets.mean2(h)))
        z = h+self.encoder.refine(h)
        denominator = x[:,1:2].mean((2,3,4),keepdim=True).clamp_min(.01)
        r = nets.mean2(x[:,2:])/denominator
        return self.read_pooled(self.fields(z,r).mean((2,3,4)), share)

    def forward(self, x, field, *, capture=False):
        require(x.ndim == 5 and x.shape[1:]==(10,64,64,64) and
                field.shape==(len(x),1,64,64,64), 'Complete paired fields required')
        denominator = x[:,1:2].mean((2,3,4),keepdim=True).clamp_min(.01)
        r = F.avg_pool3d(x[:,2:],4)/denominator
        activation = torch.cat((self.fields(self.encoder(x),r), F.avg_pool3d(field,4)),1)
        output, _ = self.read(activation)
        return (output,activation) if capture else output


def initialize(choice, rows, ids, seed):
    require(seed in nets.SEEDS and len(set(map(int,ids))) == len(ids)
            and all(rows[i]['accepted'] for i in ids), 'Invalid training selection')
    torch.manual_seed(seed)
    model = Cortical(choice)
    model.fit_scaling(torch.tensor([rows[i]['ratios'] for i in ids],dtype=torch.float32),
                      torch.tensor([[rows[i]['cortical'][0]] for i in ids],dtype=torch.float32))
    return model


def valid(model):
    state = model.state_dict()
    require(isinstance(model,Cortical) and all(torch.isfinite(t).all() for t in state.values())
            and model.regional.weight.shape==(1,6) and bool((model.regional.weight>=0).all()) and
            bool((model.spread>=.0001).all()) and
            ((model.centre[-1]==0 and model.regional.weight[0,-1]==0) if model.choice=='Matched'
            else model.centre[-1]<0), 'Invalid anatomical coefficients or normalization')
    return model.cpu().eval()
