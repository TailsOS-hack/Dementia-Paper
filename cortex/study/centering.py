"""WHV-X3. A double-precision check on the E classifier and its signed map.

Everything between loading the parameters and comparing the two implementations
uses array arithmetic independent of the original PyTorch forward and backward.
"""
from __future__ import annotations
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from cortex.study import attribution as xi,fit,freeze
from cortex.study.cache import private,write_json
from cortex.study.prepare import require,digest
from cortex.study.overlap import read

BRANCHES = ('foreground','uniform','regional','spatial')
TOL = dict(logit=.0001,score=.00001,map=.000001,identity=1e-9)


def pool(x,factor):
    c,z,y,w = x.shape
    require(factor>0 and not max(z%factor,y%factor,w%factor),'Unexpected pooling grid')
    shape = (c,z//factor,factor,y//factor,factor,w//factor,factor)
    return x.reshape(shape).mean((2,4,6),dtype='d')


def conv(x,w):
    """3-cube cross-correlation with one-voxel zero padding."""
    require(x.ndim==4 and w.shape[1:]==(len(x),3,3,3),'Unexpected filters')
    _,z,y,k = x.shape
    out = np.zeros((len(w),z,y,k),dtype='d')
    padded = np.pad(x,((0,0),(1,1),(1,1),(1,1)))
    for a,b,c in product(range(3),repeat=3):
        patch = padded[:,a:a+z,b:b+y,c:c+k]
        out += np.einsum('oc,czyx->ozyx',w[:,:,a,b,c],patch,optimize=False)
    return out


def sigmoid(t):
    y = np.exp(-np.abs(t))
    return np.where(t>=0,1.,y)/(1.+y)


def block(v,weights,key):
    v = conv(v,weights[key+'.0.weight'])
    grouped = v.reshape(4,-1)
    centered = grouped-grouped.mean(axis=1,keepdims=True)
    std = np.sqrt(np.mean(centered**2,axis=1,keepdims=True)+1e-5)
    z = (centered/std).reshape(v.shape)
    scale = weights[key+'.1.weight'][:,None,None,None]
    offset = weights[key+'.1.bias'][:,None,None,None]
    t = z*scale+offset
    return t*sigmoid(t)


def interpolate(field):
    """Fourfold center-aligned trilinear interpolation, extending edge values."""
    require(field.ndim==3 and np.isfinite(field).all(),'Nonfinite feature map')
    out = field
    for axis in range(3):
        n = out.shape[axis]
        u = np.clip((np.arange(n*4)+.5)/4-.5,0,n-1)
        lo = u.astype(np.int64)
        hi = np.minimum(n-1,lo+1)
        shape = [1,1,1]
        shape[axis] = len(u)
        mix = (u-lo).reshape(shape)
        out = np.take(out,lo,axis)*(1.-mix)+np.take(out,hi,axis)*mix
    return out


def member(x,w):
    """Compute three algebraically identical logit forms and four component fields."""
    x = np.asarray(x,dtype='d')
    require(x.ndim==4 and len(x)==10 and np.isfinite(x).all() and x[1].mean()>0
            and np.all(w['spread']>0),'Unsupported E input or scaling')
    h = block(pool(x,2),w,'encoder.body.1')
    h = block(pool(h,2),w,'encoder.body.3')
    h = block(h,w,'encoder.body.4')
    h += block(h,w,'encoder.refine')
    spatial = np.einsum('i,izyx->zyx',w['fc.weight'][0],h,optimize=False)
    bias = float(w['fc.bias'][0])
    pooled = pool(x[1:],4)
    occupied = pooled[0]
    g = occupied/occupied.mean()
    require(abs(g.mean()-1.)<1e-12,'Invalid reference field')
    a = pooled[1:]/max(occupied.mean(),.01)
    coef = w['regional.weight'][0]/w['spread']
    projected = np.einsum('i,izyx->zyx',coef,a,optimize=False)
    center = float(np.sum(w['centre']*coef))
    uncentered = a.mean((1,2,3))*coef
    terms = (a.mean((1,2,3))-w['centre'])*coef
    z = bias + spatial.mean() + terms.sum()
    original = spatial+projected
    fields = dict(original=original,foreground=original-center*g,uniform=original-center,
                  spatial=spatial,regional=projected)
    alternatives = np.array([bias+fields[k].mean() for k in ('foreground','uniform')])
    require(np.isfinite(z) and np.isfinite(alternatives).all(),'Nonfinite calculation')
    return z,alternatives,fields,uncentered,terms


def replay(x,weights,cal):
    require(len(weights)==3 and cal['slope']>0,'Expected the three E members')
    fits = [member(x,w) for w in weights]
    logits,alt,fields,uncentered,terms = zip(*fits)
    p = float(sigmoid(cal['slope']*np.mean(logits)+cal['offset']))
    alternative = sigmoid(cal['slope']*np.mean(alt,axis=0)+cal['offset'])
    factor = p*(1-p)*cal['slope']/fields[0]['original'].size
    maps = {k:interpolate(factor*np.mean([q[k] for q in fields],axis=0)) for k in fields[0]}
    err = float(np.max(abs(np.array(logits)[:,None]-np.array(alt))))
    require(np.all((alternative>=cal['threshold'])==(p>=cal['threshold'])),'Different centered call')
    return dict(logits=np.asarray(logits),score=p,maps=maps,identity=err,
                terms=np.mean(terms,axis=0),raw=np.mean(uncentered,axis=0))


def verify(errors,call):
    require(call and set(errors)==set(TOL) and all(np.isfinite(e) and 0<=e<=TOL[k]
                                                   for k,e in errors.items()),'Replay mismatch')


def compare(result,mask):
    require(mask.ndim==3 and mask.dtype==bool and mask.any(),'Invalid comparison support')
    maps = result['maps']
    ref = maps['original']
    require(np.allclose(ref,maps['spatial']+maps['regional'],rtol=1e-12,atol=1e-13),
            'Original map does not equal its components')
    r = {}
    for key in BRANCHES:
        v = xi.agreement(ref,maps[key],mask)
        r.update({key+'_'+name:a for name,a in v.items()})
    for key,field in maps.items():
        pos = np.maximum(field,0.)
        denom = float(pos.sum())
        r[key+'_outside'] = float(pos[~mask].sum()/denom) if denom>xi.EPS else None
        r[key+'_eligible'] = int(xi.top(field[mask]) is not None)
    a,b = [float(abs(maps[t]).sum()) for t in ('regional','spatial')]
    r['regional_mass_share'] = a/(a+b) if a+b>xi.EPS else None
    terms,raw = result['terms'],result['raw']
    use = (abs(terms)>=1e-5)&(abs(raw)>=1e-5)
    r.update(terms=int(use.sum()),opposite=int(np.sum((terms*raw<0)&use)),
             positive_hidden=int(np.sum((terms>0)&(raw<0)&use)))
    r['opposite_fraction'] = r['opposite']/r['terms'] if r['terms'] else None
    return r


def weights(models):
    return [{k:v.detach().cpu().numpy().astype('d') for k,v in m.state_dict().items()} for m in models]


def original(root,lock,role):
    from cortex import inference,networks
    import torch
    data = lock['arms']['E']
    if role<0:
        return inference.Ensemble.load(root/'run/frozen/E.pt',data['sha256'])
    models = []
    for seed in networks.SEEDS:
        key = f'fold{role}_{seed}'
        record = root/'run/E'/(key+'.json')
        state = record.with_suffix('.pt')
        require(digest(record)==data['records'][key] and read(record)['model_hash']==digest(state),
                'Changed model fit or parameters')
        model = networks.make_model('E')
        model.load_state_dict(torch.load(state,map_location='cpu',weights_only=True),strict=True)
        models.append(model)
    return inference.Ensemble('E',models,data['calibration'])


def run(root):
    import torch
    out = root/'centering'
    private(out)
    torch.set_num_threads(4)
    lock = freeze.verify_lock(root/'tensors',root/'run')
    report = read(root/'report/validation.json')
    require(lock['candidate']=='E' and report['lock']==digest(root/'run/lock.json'),'Wrong candidate')
    cal = lock['arms']['E']['calibration']
    nets = {role:original(root,lock,role) for role in (-1,0,1,2,3)}
    params = {role:weights(net.models) for role,net in nets.items()}
    roster = fit.manifest(root/'tensors')
    summary = {}
    for group in ('val','train'):
        inputs = [(i,r) for i,r in enumerate(roster) if r['split']==group]
        maxima = {k:0. for k in TOL}
        findings = []
        for j,(i,r) in enumerate(inputs):
            with fit.load_array(root/'tensors',i,r) as a:
                x = a['x']
            role = -1 if group=='val' else lock['folds'][j]
            base = nets[role].explain(x)
            if group=='val':
                target = report['models']['E']['probabilities'][j]
                with np.load(root/'report/attribution'/f'E_{j:02}.npz',allow_pickle=False) as a:
                    require(np.array_equal(base.signed,a['signed']),'Validation map changed')
            else:
                target = lock['arms']['E']['oof'][j]
            require(abs(base.probability-target)<=1e-6 and
                    base.called_ad==(target>=cal['threshold']),'Original score replay failed')
            result = replay(x,params[role],cal)
            errors = dict(score=max(abs(result['score']-base.probability),abs(result['score']-target)),
                          logit=float(max(abs(result['logits']-base.raw))),
                          identity=result['identity'],map=float(abs(result['maps']['original']-base.signed).max()))
            verify(errors,(result['score']>=cal['threshold'])==base.called_ad)
            maxima = {k:max(maxima[k],errors[k]) for k in TOL}
            findings.append(compare(result,x[1]>.1))
            print(f'X3 {group} · independent spatial calculation {j+1}/{len(inputs)}',flush=True)
        estimates = {k:xi.summary([r[k] for r in findings]) for k in findings[0]}
        counts = {k:sum(r[k] for r in findings) for k in estimates if k.endswith('_eligible') or
                  k in ('terms','opposite','positive_hidden')}
        summary[group] = dict(n=len(inputs),maximum=maxima,estimates=estimates,counts=counts)
    require(lock==freeze.verify_lock(root/'tensors',root/'run'),'Seal changed')
    write_json(out/'summary.json',dict(version='WHV-X3',pilot=report['lock'],summary=summary,
               method=digest(Path(__file__)),statistics=digest(Path(xi.__file__)),limits=TOL))
    print('Independent arithmetic and re-centering checks complete.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
