"""WHV-L18. Signed 3D fields, selective contribution removal and left-right reversal."""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cortex.study import cortical_lock as seal, cortical_check as audit, cortical_report as report
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


OUT = report.OUT/'fields'
RULES = ('zero','balanced','threshold')
ARMS = ('Matched','Temporal')


def identity(root):
    return dict(code=digest(Path(__file__)),analysis=digest(root/report.OUT/'recheck.json'),
                model=digest(Path(seal.models.__file__)),score=digest(Path(seal.__file__)),
                rule=digest(Path(seal.base.__file__)),target='uncalibrated ensemble AD logit')


def grad_cam(models,x,field):
    """Average gradients by channel before summation. Preserve both signs."""
    require(len(models)==3 and x.shape==(1,10,64,64,64) and field.shape==(1,1,64,64,64),
            'Wrong ensemble or field dimensions')
    raw,layers = zip(*(model(x,field,capture=True) for model in models),strict=True)
    target = torch.stack(raw).mean()
    gradients = torch.autograd.grad(target,layers)
    parts = []
    for gradient, layer in zip(gradients,layers,strict=True):
        require(layer.shape==(1,49,16,16,16) and torch.isfinite(gradient).all(),
                'Invalid final grid')
        alpha = gradient.mean((2,3,4),keepdim=True)
        parts.append((layer.detach()*alpha).sum(1)[0])
    signed = torch.stack(parts).sum(0)
    require(torch.isfinite(signed).all(),'Nonfinite signed field')
    with torch.no_grad():
        neutral = [m.read(a,neutral=True)[0].item() for m,a in zip(models,layers,strict=True)]
    return [v.item() for v in raw],neutral,signed.numpy()


def positive(field,mask):
    require(field.shape==(16,16,16) and mask.shape==(64,64,64) and
            mask.dtype==bool and mask.any(),'Bad spatial comparison')
    up = F.interpolate(torch.from_numpy(field.copy())[None,None],size=(64,64,64),
                       mode='trilinear',align_corners=False)[0,0].numpy()
    mass = np.maximum(up.astype('d'),0.)
    return float(mass[mask].sum()/mass.sum()) if mass.any() else None


def cosine(a,b):
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            'Invalid signed grid')
    x,y = a.astype('d'),b.astype('d')
    normal = np.sqrt((x*x).sum()*(y*y).sum())
    return float(np.clip((x*y).sum()/normal,-1.,1.)) if normal else None


def classify(raw,spec):
    z = seal.base.value(raw)
    p = seal.base.probability(raw,spec)
    calls = dict(zero=bool(z>=0))
    for rule in RULES[1:]:
        t = spec[rule]
        require(t is None or np.isfinite(p),'Threshold without calibrated score')
        calls[rule] = None if t is None else bool(p>=t)
    return dict(seed=raw,score=z,p=float(p) if np.isfinite(p) else None,calls=calls)


def observe(models,x,field,pred,spec):
    a,b,normal = grad_cam(models,x,field)
    require(a==pred,'Sealed prediction did not repeat')
    reverse,_,other = grad_cam(models,x.flip(-1),field.flip(-1))
    restored = np.ascontiguousarray(other[...,::-1])
    if models[0].choice=='Matched':
        require(a==b,'Blank term affected a score')
    mask = x[0,1].numpy()>0
    row = dict(original=classify(a,spec),reversed=classify(reverse,spec),
               neutral=classify(b,spec),inside=positive(normal,mask),
               reversed_inside=positive(restored,mask),cosine=cosine(normal,restored))
    return row,np.stack([normal,restored])


def distribution(values):
    a = np.asarray([v for v in values if v is not None],float)
    require(np.isfinite(a).all(),'Nonfinite distribution')
    return dict(planned=len(values),defined=len(a),mean=float(a.mean()) if a.size else None,
                quantiles=np.quantile(a,[.05,.5,.95]).tolist() if a.size else None)


def summarize(entries):
    out = {}
    kept = [v for v in entries if v is not None]
    require(kept and all(set(v['arms'])==set(ARMS) for v in kept),'Incomplete paired fields')
    for arm in ARMS:
        rows = [v['arms'][arm] for v in kept]
        item = {k:distribution([r[k] for r in rows]) for k in ('cosine','inside','reversed_inside')}
        for change in ('reversed','neutral'):
            impacts = {}
            for rule in RULES:
                pairs = [(r['original']['calls'][rule],r[change]['calls'][rule]) for r in rows]
                require(all((a is None)==(b is None) for a,b in pairs),'Decision support changed')
                impacts[rule] = dict(available=sum(a is not None for a,b in pairs),
                                     different=sum(a!=b for a,b in pairs))
            delta = [r[change]['score']-r['original']['score'] for r in rows]
            item[change] = dict(decisions=impacts,change=distribution(delta),
                                magnitude=distribution(list(map(abs,delta))))
        out[arm] = item
    paired = []
    for v in kept:
        a,b = (v['arms'][k]['cosine'] for k in ARMS)
        paired.append(b-a if a is not None and b is not None else None)
    return dict(planned=len(entries),supported=len(kept),arms=out,
                change_in_cosine=distribution(paired))


def run(root):
    torch.set_num_threads(2)
    rows,raw,cuts,_,proofs = audit.checked(root)
    out = root/OUT
    require(not out.is_symlink(),'Linked field output')
    private(out)
    start = identity(root)
    store(out/'method.json',packed(start))
    grids = {m:seal.members(root,False,proofs[0],m) for m in (3,5,6)}
    stamp = digest(root/seal.data.INPUT/'method.json')
    entries = []
    for i,row in enumerate(rows):
        path = out/f'{i:03}.npz'
        log = path.with_suffix('.json')
        require(not log.is_symlink() and not path.is_symlink(),'Linked spatial data')
        if not row['accepted']:
            require(not path.exists() and not log.exists(),'Spatial result for rejected scan')
            entries.append(None)
            continue
        key = 7^seal.design.group_key(row['origin']['center'])
        if not log.exists():
            x,field = seal.arrays(root,row,stamp)
            recorded = {}
            arrays = {}
            for arm in ARMS:
                outputs = raw[i][str(key)][arm]
                spec = cuts[str(key)]['models'][arm]
                recorded[arm],arrays[arm] = observe(grids[key][arm],x,field,outputs,spec)
            b = BytesIO()
            np.savez_compressed(b,**arrays)
            store(path,b.getvalue())
            store(log,packed(dict(i=i,mask=key,arms=recorded,fields=digest(path))))
        entry = read(log)
        require(entry['i']==i and entry['mask']==key and digest(path)==entry['fields'],
                'Wrong signed field')
        entries.append(entry)
        if (i+1)%20==0:
            print('L18 · original and mirrored fields',i+1,'of',len(rows),flush=True)
    require(identity(root)==start,'Different scores during spatial analysis')
    store(out/'summary.json',packed(dict(method=start,records=entries,summary=summarize(entries))))
    print('L18 · completed paired signed-field analysis')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
