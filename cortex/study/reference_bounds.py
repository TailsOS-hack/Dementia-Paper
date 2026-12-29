"""WHV-X5. Exact sign and linear contrast ranges over eight reference choices.

Replays X4 inputs only. No training, input perturbation or effect on the app.
"""
from __future__ import annotations
from collections import defaultdict
from itertools import product
from pathlib import Path
import argparse

import numpy as np
import torch
from torch.nn import functional as F

from cortex import inference,networks
from cortex.study import attribution as xi,freeze,reference_fields as x4
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

N = x4.REGIONS
TOL = 1e-9
INNER = np.arange(1,N+1,dtype=float)/(N+1)
VERTICES = np.array(list(product([0.,1.],repeat=N)))


def bounds(base,weights):
    """One interval per array element. Each needs its own extremizing vector."""
    a,d = np.asarray(base,dtype='d'),np.asarray(weights,dtype='d')
    require(d.shape==(N,*a.shape) and a.size>0 and np.isfinite(a).all() and np.isfinite(d).all(),
            'Invalid reference coefficients')
    return a+np.minimum(0.,d).sum(0),a+np.maximum(0.,d).sum(0)


def fractions(lo,hi,eps=xi.EPS):
    """Return strict signs. A bound touching the tolerance is not a strict reversal."""
    require(lo.ndim==1 and len(lo)>0 and lo.shape==hi.shape and np.all(lo<=hi) and
            np.isfinite(lo).all() and np.isfinite(hi).all() and np.isfinite(eps) and eps>0,
            'Invalid signed interval')
    a,b,c = lo>eps,hi < -eps,(lo < -eps)&(hi>eps)
    return dict(positive=float(a.mean()),negative=float(b.mean()),both=float(c.mean()),
                boundary=float((~(a|b|c)).mean()))


def reconstruct(x,net,modes,called):
    """Compute interpolated linear coefficients. Independently differentiate a mixture."""
    data = torch.as_tensor(x,dtype=torch.float32)[None]
    shape = x.shape[1:]
    with torch.no_grad():
        activations = [m(data,capture=True)[1].double() for m in net.models]
        occ = F.avg_pool3d(data[:,1:2].double(),4)
    alpha = torch.from_numpy(INNER).view(1,-1,1,1,1)
    values,layers,coeffs = [],[],[]
    p = modes['original']['p']
    count = occ.numel()
    require(net.arm=='E' and len(net.models)==3 and 0.<p<1.,'Invalid derivative')
    for a,model in zip(activations,net.models,strict=True):
        mean = model.centre.double()
        lf,_,_ = x4.transform(a,occ,mean,'foreground')
        lt,_,_ = x4.transform(a,occ,mean,'tissue')
        shift = lt.detach()[:,x4.WIDTH:] - lf.detach()[:,x4.WIDTH:]
        require(shift.mean((2,3,4)).abs().max().item()<=TOL,'Mean changed')
        # One term in the calibrated AD probability gradient per member and tissue.
        w = model.regional.weight[0].detach().double()/model.spread.double()
        coeffs.append(shift*w.view(1,N,1,1,1))
        mixed = torch.cat((a[:,:x4.WIDTH],
                           lf.detach()[:,x4.WIDTH:]*(1.-alpha)+lt.detach()[:,x4.WIDTH:]*alpha),1)
        layer = mixed.detach().requires_grad_(True)
        pooled = layer.mean((2,3,4))[0]
        sp = torch.dot(pooled[:x4.WIDTH],model.fc.weight[0].detach().double())
        logit = sp+model.fc.bias[0].detach().double()+torch.dot(pooled[x4.WIDTH:],w)
        values.append(logit.reshape(1))
        layers.append(layer)
    s = networks.score(values,net.slope,net.offset)
    grad = torch.autograd.grad(s[0],layers)
    direct = sum(inference.to_grid('E',f.detach(),g,shape) for f,g in zip(layers,grad,strict=True))
    factor = p*(1.-p)/count
    d = F.interpolate(sum(coeffs)*(factor*net.slope/len(coeffs)),size=shape,mode='trilinear',
                      align_corners=False)[0].numpy()
    base = modes['foreground']['field']
    end = modes['tissue']['field']
    errors = dict(
        endpoint=float(np.max(abs(base+d.sum(0)-end))),
        interior=float(np.max(abs(base+np.einsum('j,jzyx->zyx',INNER,d)-direct.numpy()))),
        zero_mean=float(np.max(abs(d.mean((1,2,3))))),
        probability=abs(float(s[0].detach())-p),
        logits=float(np.max(abs(torch.cat(values).detach().numpy()-modes['original']['logits']))))
    require(all(np.isfinite(z) and z<=TOL for z in errors.values()) and
            (float(s[0].detach())>=net.threshold)==called,'Interior or endpoint parity failure')
    return d,factor,errors


def assess(original,base,d,factor):
    """All vectors already use the predicted direction in the original foreground."""
    require(original.shape==base.shape and original.ndim==1 and len(original)>1 and
            np.isfinite(original).all() and np.isfinite(factor) and factor>0,'Invalid original map')
    low,high = bounds(base,d)
    larger = max(xi.EPS,.01*float(np.max(abs(original))))
    out = {f'all_{k}':v for k,v in fractions(low,high).items()}
    out['all_wide'] = fractions(low,high,larger)['both']
    h = xi.top(original)
    if h is None or h.all():
        return out,None
    out.update({f'top_{k}':v for k,v in fractions(low[h],high[h]).items()})
    out['top_wide'] = fractions(low[h],high[h],larger)['both']
    out['top_original'] = float(h.mean())
    def contrast(a):
        return (a[...,h].mean(-1)-a[...,~h].mean(-1))/factor
    coefficients = np.r_[contrast(base),contrast(d)]
    a,b = bounds(coefficients[0],coefficients[1:])
    out.update(original=float(contrast(original)),foreground=float(coefficients[0]),
               tissue=float(coefficients.sum()),separate_minimum=float(a),separate_maximum=float(b))
    return out,coefficients


def shared(x):
    """A single reference across all people. Extremize only after averaging."""
    x = np.asarray(x,dtype='d')
    require(x.ndim==2 and x.shape[0]>0 and x.shape[1]==N+1 and np.isfinite(x).all(),
            'Expected a matrix of participant coefficients')
    c = x.mean(0)
    a,b = bounds(c[0],c[1:])
    check = c[0]+(VERTICES*c[1:]).sum(1)
    error = float(max(abs(check.min()-a),abs(check.max()-b)))
    require(np.isfinite(check).all() and error<=TOL,'Vertex audit failed')
    r = dict(n=len(x),minimum=float(a),maximum=float(b),tolerance_error=error,
             minimum_interval=None,maximum_interval=None)
    if len(x)>1:
        rng = np.random.default_rng(4816)
        chunks = []
        for _ in range(40):
            m = x[rng.integers(0,len(x),(250,len(x)))].mean(1)
            chunks.append(np.array(bounds(m[:,0],m[:,1:].T)))
        lo,hi = np.concatenate(chunks,axis=1)
        r.update(minimum_interval=np.quantile(lo,[.025,.975]).tolist(),
                 maximum_interval=np.quantile(hi,[.025,.975]).tolist())
    return r


def summarize(rows):
    """Keep failed and ineligible scans in the flow. Average repeats before people."""
    people = sorted(set(r['person'] for r in rows))
    good = [r for r in rows if 'metrics' in r]
    data = defaultdict(list)
    for r in good:
        data[r['person']].append(r)
    result = dict(people=len(people),acquired=len(rows),usable=len(good),usable_people=len(data),
                  eligible=sum(r['line'] is not None for r in good),eligible_people=0,shared=None)
    if not good:
        return result
    result['errors'] = {k:max(r['checks'][k] for r in good) for k in good[0]['checks']}
    keys = sorted(set().union(*(set(r['metrics']) for r in good)))
    scores = {}
    for k in keys:
        series = []
        for p in people:
            v = [r['metrics'][k] for r in data.get(p,[]) if k in r['metrics']]
            series.append(float(np.mean(v)) if v else None)
        scores[k] = xi.summary(series)
    result['estimates'] = scores
    coef = []
    for p in people:
        stack = [r['line'] for r in data.get(p,[]) if r['line'] is not None]
        if stack:
            coef.append(np.mean(stack,axis=0))
    if coef:
        check = shared(coef)
        result.update(shared=check,eligible_people=len(coef))
        require(scores['top_both']['n']==len(coef) and
                scores['separate_minimum']['mean']-TOL<=check['minimum'] and
                check['maximum']<=scores['separate_maximum']['mean']+TOL,
                'Inconsistent independent limits')
    return result


def identity(root,key):
    name = root/'reference-fields'/(key+'.json')
    data = read(name)
    require(data['source']==key and data['id']=='WHV-X4' and data['signature']==x4.identity(root,key),
            'Incorrect original reference study')
    return dict(previous=digest(name),method=digest(Path(__file__)),
                plan=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/reference-bounds.md'))


def matched(flow,prior):
    require(all(flow[k]==prior[k] for k in ('people','acquired','usable','usable_people')) and
            (not flow['usable'] or flow['eligible']==prior['counts']['original_predicted_eligible']),
            'X4 eligibility changed')
    return flow


def save(path,item):
    if path.exists():
        require(read(path)==item,'Conflicting earlier result')
    else:
        write_json(path,item)


def run(root,key):
    require(key in x4.STUDIES,'Unexpected sample')
    out = root/'reference-bounds'
    private(out)
    signature = identity(root,key)
    prior = read(root/'reference-fields'/(key+'.json'))['summary']
    lock = freeze.verify_lock(root/'tensors',root/'run')
    require(lock['candidate']=='E','Wrong model')
    torch.set_num_threads(dict(bridge=4,harmony=3,motion=2)[key])
    net = inference.Ensemble.load(root/'run/frozen/E.pt',lock['arms']['E']['sha256'])
    it = dict(bridge=x4.bridge,harmony=x4.harmony,motion=x4.motion)[key]
    rows = []
    for person,condition,x,p,stored in it(root):
        row = dict(person=person,condition=condition)
        if x is not None:
            require(x.shape==(10,64,64,64) and x.dtype==np.float32 and
                    (stored is None or stored.shape==x.shape[-3:]),'Unexpected input')
            modes,errors,called = x4.calculate(x,net,p,stored)
            d,factor,checks = reconstruct(x,net,modes,called)
            target = 1. if called else -1.
            mask = x[1]>.1
            field = modes['original']['field']
            baseline = modes['foreground']['field']
            metrics,line = assess(target*field[mask],target*baseline[mask],target*d[:,mask],factor)
            row.update(metrics=metrics,line=line,checks=checks)
            del d,modes
        rows.append(row)
        if len(rows)%10==0:
            print('X5',key,len(rows),'records',flush=True)
    if key=='motion':
        result = {k:matched(summarize([r for r in rows if r['condition']==k]),prior[k])
                  for k in x4.motion_transfer.CONDITIONS}
        require(sum(r['acquired'] for r in result.values())==436,'Missing conditions')
    else:
        result = matched(summarize(rows),prior)
    require(signature==identity(root,key) and lock==freeze.verify_lock(root/'tensors',root/'run'),
            'Inputs changed during calculation')
    save(out/(key+'.json'),dict(id='WHV-X5',source=key,signature=signature,summary=result))
    print('X5 verified',key,len(rows),'observations')


def combine(root):
    folder = root/'reference-bounds'
    parts = {}
    for key in x4.STUDIES:
        data = read(folder/(key+'.json'))
        require(data['id']=='WHV-X5' and data['source']==key and data['signature']==identity(root,key),
                'Different study protocol')
        parts[key] = data['summary']
    save(folder/'summary.json',dict(id='WHV-X5',method=digest(Path(__file__)),summary=parts,
         sources={k:digest(folder/(k+'.json')) for k in x4.STUDIES}))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('sample',choices=(*x4.STUDIES,'combine'))
    args = cli.parse_args()
    if args.sample=='combine':
        combine(args.root)
    else:
        run(args.root,args.sample)
