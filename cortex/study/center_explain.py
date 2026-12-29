"""WHV-L1. Direct checks on center-excluded 3D models and their explanations."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

from cortex import inference,networks
from cortex.study import attribution as xi,center_lock as lock,center_networks as nets
from cortex.study.prepare import require


SPATIAL=('E','V')
EPS=1.e-12


def ensemble(models,kind,params):
    require(kind in nets.ARMS and len(models)==3 and all(m.kind==kind for m in models),
            'Wrong center ensemble')
    if params['slope'] is None:
        return None
    # The prediction engine needs an internal threshold to compute an AD-target map.
    # A missing operating point always returns no class call in the research record.
    rules=dict(params)
    if rules['threshold'] is None:
        rules['threshold']=.5
    return inference.Ensemble('E' if kind in SPATIAL else kind,models,rules)


class Predictor:
    """All decisions use the actual locked rule. Missing cutoffs stay missing."""
    def __init__(self,models,kind,params):
        self.models=[m.cpu().eval() for m in models]
        self.kind=kind
        self.params=params
        self.net=ensemble(self.models,kind,params)
        self.cut=params['threshold']
        require(self.net is not None or self.cut is None,'No threshold without calibration')

    def pack(self,values):
        raw=lock.value(values)
        p=lock.probability(values,self.params)
        require(np.isfinite(raw) and (self.net is None or 0<=p<=1),'Invalid score')
        return dict(raw=raw,p=None if self.net is None else p,
                    call=None if self.cut is None else bool(p>=self.cut))

    @torch.no_grad()
    def score(self,x,reference=None):
        z=lock.predict(self.models,x,self.kind)
        if reference is not None:
            require(z==reference,'Different CPU logits from the sealed outer prediction')
        return self.pack(z)


def coefficients(model,means):
    """Closed-form derivative of the logit with respect to pooled features.

    The final tensor includes the already weighted local features in V.
    These derivatives verify attribution at that layer. They are not an
    end-to-end derivative with respect to tissue masks.
    """
    a=np.asarray(means,dtype='d')
    ws=model.fc.weight.detach().numpy()[0].astype('d')
    beta=model.regional.weight.detach().numpy()[0].astype('d')
    center=model.centre.detach().numpy().astype('d')
    scale=model.spread.detach().numpy().astype('d')
    require(a.shape==(len(ws)+8,) and np.isfinite(a).all() and (scale>0).all(),
            'Incorrect layer dimension')
    if model.kind=='E':
        return np.r_[ws,beta/scale]
    require(model.kind=='V' and len(beta)==5,'Expected the local anatomical model')
    c,_,l,h,v,a0,_,_=a[-8:]
    total=max(h+v,.000001)
    r=np.array([-h,-a0,-c,l,v/total])
    slopes=beta*(1.-np.tanh(.5*(r-center)/scale)**2)/scale
    g=np.zeros(8)
    g[0],g[2],g[3],g[5]=-slopes[2],slopes[3],-slopes[0],-slopes[1]
    if h+v>=.000001:
        g[3]-=slopes[4]*v/total**2
        g[4]=slopes[4]*h/total**2
    else:
        g[4]=slopes[4]/total
    return np.r_[ws,g]


def independent(model,layer,score,slope):
    """Analytic chain rule and double-precision summation before interpolation."""
    v=layer.detach()[0]
    require(tuple(v.shape[1:])==(16,16,16),'Unexpected native map grid')
    pooled=v.mean((1,2,3)).numpy()
    weights=coefficients(model,pooled)
    scale=score*(1.-score)*slope/(3*16**3)
    out=np.einsum('c,cijk->ijk',weights*scale,v.numpy(),optimize=False)
    return F.interpolate(torch.from_numpy(out)[None,None],size=(64,)*3,
                         mode='trilinear',align_corners=False)[0,0].numpy()


@torch.no_grad()
def parts(model,layer,reference):
    pooled=layer.detach().mean((2,3,4))
    trained=pooled[:,:-8]
    width=networks.WIDTH
    global_term=F.linear(trained[:,:width],model.fc.weight[:,:width]).item()
    local_term=0.
    if model.kind=='V':
        local_term=F.linear(trained[:,width:],model.fc.weight[:,width:]).item()
    anatomy=model.regional(model.terms(pooled[:,-8:])).item()
    bias=model.fc.bias.item()
    no_space=(model.fc.bias+anatomy).item()
    no_focus=F.linear(trained[:,:width],model.fc.weight[:,:width],model.fc.bias).item()
    no_focus=float(np.float32(no_focus)+np.float32(anatomy))
    total=math.fsum([bias,anatomy,global_term,local_term])
    require(abs(total-reference)<1.e-4,'Contributions do not reproduce the prediction')
    return dict(intercept=bias,regional=anatomy,global_term=global_term,local=local_term,
                reduced=no_space,unweighted=no_focus,add_error=abs(total-reference))


def gradients(g,x):
    g=np.abs(g.detach().numpy()[0]).astype('d')
    require(g.shape==x.shape and np.isfinite(g).all(),'Invalid full-input derivatives')
    active=x[1]>0
    require(active.any(),'Empty field')
    totals=g.sum((1,2,3))
    axes=[]
    for j in range(3):
        dims=tuple(k for k in range(3) if k!=j)
        tissue=active.any(axis=dims)
        signal=(g[0]*active).sum(axis=dims)
        require(not np.any(signal[~tissue]),'Derivative outside occupied set')
        axes.append(dict(planes=int(tissue.sum()),any=int((signal>0).sum()),
                         active=int((signal>EPS).sum()),total=float(signal.sum())))
    return dict(axes=axes,by_channel=totals.tolist(),signal=float(totals[0]),
                other=float(totals[1:].sum()),intensity_inside=axes[0]['total'])


def focus_profile(x,signed):
    tissue=x[1]>.1
    require(tissue.any() and signed.shape==tissue.shape,'No map support')
    roi=tissue&(x[5:8].sum(axis=0)>0)
    positive=np.maximum(signed,0.)
    magnitude=positive[tissue].sum(dtype='d')
    decile=xi.top(signed[tissue])
    return dict(share=float(roi.sum()/tissue.sum()),
                positive=float(positive[roi].sum(dtype='d')/magnitude) if magnitude>EPS else None,
                decile=float(roi[tissue][decile].mean()) if decile is not None else None,
                mask=xi.mass_profile(signed,tissue))


def match(x,signed,seed):
    choices=xi.Blocks(x,signed)
    ids=choices.highest(.10)
    if ids is None:
        return None,None
    rng=np.random.Generator(np.random.PCG64(seed))
    controls=[choices.control(ids,rng,low=i==0) for i in range(5)]
    sets=[ids]+[v for v,d in controls]
    require(len(sets)==6 and all(len(ids)==len(set(z)) and
            not set(ids).intersection(z) for z in sets[1:]),'Invalid matched blocks')
    details=dict(count=len(ids),fraction=choices.fraction(ids),low=controls[0][1],
                 random={k:float(np.mean([d[k] for _,d in controls[1:]])) for k in controls[0][1]})
    return [choices.mask(v) for v in sets],details


def effects(base,scores):
    delta=base-np.asarray(scores,'d')
    require(delta.shape==(6,) and np.isfinite(delta).all() and np.abs(delta).max()<=1.,
            'Invalid deletion scores')
    high,low=map(float,delta[:2])
    controls=float(delta[2:].mean())
    return dict(high=high,low=low,random=controls,relative=high-controls,vs_low=high-low,
                absolute=float(abs(high)-np.abs(delta[2:]).mean()))


@torch.no_grad()
def deletion(predictor,x,base,heat,seed,blur):
    masks,details=match(x,heat.signed,seed)
    if masks is None:
        return None
    require(np.isfinite(blur).all() and blur.shape==x.shape,'Mismatched intervention volume')
    for k,n in [('all',10),('intensity',1)]:
        values=[]
        doses=[]
        for region in masks:
            v=x.copy()
            v[:n,region]=blur[:n,region]
            doses.append(float(np.abs(v[:n,region]-x[:n,region]).sum(dtype='d')))
            # One person at a time to preserve the ordinary calculation.
            p=predictor.net.predict(v)[0]
            require(p.shape==(1,) and 0<=p[0]<=1,'Invalid intervention score')
            values.append(float(p[0]))
        details[k]=effects(base,values)
        details[k].update(dose=doses[0],matched_dose=float(np.mean(doses[2:])))
    return details


def inspect(predictor,x,sealed,seed,blur=None):
    """Use the full input even when no operating point is available."""
    require(predictor.kind in SPATIAL and x.shape==(10,64,64,64) and x.dtype==np.float32
            and np.isfinite(x).all(),'Bad explanation input')
    data=torch.from_numpy(x)[None].requires_grad_(True)
    with torch.enable_grad():
        logits,layers=zip(*(m(data,capture=True) for m in predictor.models),strict=True)
        gradient=torch.autograd.grad(torch.stack(logits).mean(),data)[0]
    full=[float(v.detach()[0]) for v in logits]
    if sealed is not None:
        require(full==sealed,'Attribution did not use the sealed score')
    values=predictor.pack(full)
    require(values==predictor.score(x,sealed),'Differentiation changed the output')
    terms=[parts(m,h,y) for m,h,y in zip(predictor.models,layers,full,strict=True)]
    output=dict(full=values,gradient=gradients(gradient,x),map=None,
                limited=predictor.pack([v['reduced'] for v in terms]),
                terms={k:float(np.mean([v[k] for v in terms])) for k in
                       ('intercept','regional','global_term','local')},
                reconstruction=max(v['add_error'] for v in terms))
    if predictor.kind=='V':
        output.update(without_local=predictor.pack([v['unweighted'] for v in terms]))
    with torch.no_grad():
        reduced=nets.reduce_input(data.detach(),predictor.kind)
        cached=[float(m.reduced(reduced)[0].item()) for m in predictor.models]
    output['pool_difference']=float(np.max(np.abs(np.array(full)-cached)))
    require(output['pool_difference']<=2.e-4,'Unexpected average-pooling discrepancy')
    if predictor.net is None:
        return output,None
    net=predictor.net
    item=net.explain(x)
    p=values['p']
    require(item.layer==(16,16,16) and item.raw==full and abs(item.probability-p)<=1.e-6
            and (predictor.cut is None or item.called_ad==values['call']),
            'Score or decision changed under explanation')
    reference=np.add.reduce([independent(m,h,p,net.slope) for m,h in
                             zip(predictor.models,layers,strict=True)])
    diff=float(np.abs(reference-item.signed).max())
    amplitude=float(np.abs(reference).max())
    require(diff<=1.e-7+1.e-4*amplitude,'Analytical map and automatic gradients disagree')
    tissue=x[1]>.1
    output['map']=dict(profile=focus_profile(x,item.signed),positive=item.display(tissue,'AD') is not None,
                       parity=max(item.error,abs(item.probability-p)),error=diff,peak=amplitude)
    if blur is not None:
        output['edit']=deletion(predictor,x,p,item,seed,blur)
    return output,item.signed


def audit_case(predictors,x,expected,i):
    blur=ndimage.gaussian_filter(x,(0,1.5,1.5,1.5),mode='constant',cval=0.)
    maps={}
    results={}
    for kind in SPATIAL:
        row,signed=inspect(predictors[kind],x,expected[kind],731003+int(i),blur)
        results[kind]=row
        if signed is not None:
            maps[kind]=signed
    results['agreement']=xi.agreement(maps['E'],maps['V'],x[1]>.1) if len(maps)==2 else None
    return results
