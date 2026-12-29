"""WHV-X6. Positive Grad-CAM signal under one shared, output-preserving reference.

Use the same arrays and masks as X5. This never fits a disease classifier.
All individual coefficients and spatial measurements remain in memory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cortex import inference,networks
from cortex.study import attribution as xi,freeze,reference_bounds as x5,reference_fields as x4
from cortex.study import retention_limits as limits
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

N = limits.CHANNELS
TOL = 1.e-9
METHOD = 'WHV-X6'
ROOT = 'reference-retention'
CONTROL = {'foreground':np.zeros(N),'tissue':np.ones(N)}


def fixed_field(x,net,choice,called,original):
    """Build a fresh readout. Differentiate the probability for the called class."""
    u = torch.from_numpy(limits.cube(choice)).reshape(1,N,1,1,1)
    data = torch.as_tensor(x,dtype=torch.float32)[None]
    f = F.avg_pool3d(data[:,1:2].double(),4)
    require(f.mean().item()>0. and net.arm=='E' and len(net.models)==3,'Invalid ensemble input')
    common = f/f.mean()
    layers,logits = [],[]
    for m in net.models:
        with torch.no_grad():
            raw = m(data,capture=True)[1].double()
            t = raw[:,networks.WIDTH:]
            scale = t.mean((2,3,4),keepdim=True)
            ratio = torch.where(scale>xi.EPS,t/scale.clamp_min(xi.EPS),common)
            reference = common+u*(ratio-common)
            require(float((reference.mean((2,3,4))-1.).abs().max())<=1.e-12,
                    'Invalid fixed reference')
            t0 = t-reference*m.centre.double().reshape(1,N,1,1,1)
            a = torch.cat((raw[:,:networks.WIDTH],t0),dim=1)
        a.requires_grad_(True)
        p = a.mean((2,3,4))
        spatial = F.linear(p[:,:networks.WIDTH],m.fc.weight.detach().double(),m.fc.bias.detach().double())
        regional = F.linear(p[:,networks.WIDTH:]/m.spread.double(),m.regional.weight.detach().double())
        layers.append(a)
        logits.append((spatial+regional).reshape(1))
    values = torch.cat(logits)
    prob = torch.sigmoid(net.offset+net.slope*values.mean())
    discrepancy = float(np.max(np.abs(values.detach().numpy()-original['logits'])))
    score = float(prob.detach())
    require(discrepancy<=TOL and abs(score-original['p'])<=TOL and
            (score>=net.threshold)==called,'Different fixed prediction')
    gradients = torch.autograd.grad(prob if called else 1.-prob,layers)
    cam = torch.stack([a.detach()*g.mean((2,3,4),keepdim=True)
                       for a,g in zip(layers,gradients,strict=True)]).sum((0,2))
    field = F.interpolate(cam[:,None],size=x.shape[1:],mode='trilinear',align_corners=False)
    return field[0,0].numpy(),dict(logit=discrepancy,probability=abs(score-original['p']))


def coefficients(modes,mask,called,d):
    """Return the normalized columns for the original highlighted positions."""
    require(mask.dtype==bool and mask.any() and d.shape==(N,*mask.shape) and
            all(modes[k]['field'].shape==mask.shape for k in ('original',*CONTROL)),
            'Incompatible spatial support')
    sign = 1. if called else -1.
    old = modes['original']['field'][mask]*sign
    require(np.isfinite(old).all(),'Nonfinite original')
    h = xi.top(old)
    if h is None or h.all():
        return None
    mass = float(old[h].sum(dtype='d'))
    require(mass>xi.EPS and old[h].min()>xi.EPS,'Missing original signal')
    a = sign*modes['foreground']['field'][mask][h]
    changes = sign*d[:,mask][:,h]
    z = limits.validate(np.vstack([a,changes])/mass)
    endpoint = 0.
    for k,w in CONTROL.items():
        actual = np.maximum(sign*modes[k]['field'][mask][h],0.).sum(dtype='d')/mass
        require(np.isfinite(actual),'Undefined endpoint')
        endpoint = max(endpoint,abs(float(actual)-limits.retained(z,w)))
    require(endpoint<=TOL,'Different named reference ratio')
    return z,h,mass,endpoint


def checked(x,net,modes,d,called,fixed,terms):
    actual,errors = fixed_field(x,net,fixed,called,modes['original'])
    target = modes['foreground']['field'].copy()
    for j,v in enumerate(fixed):
        target += v*d[j]
    target *= 1. if called else -1.
    errors['field'] = float(np.max(abs(target-actual)))
    if terms is not None:
        z,h,mass,endpoint = terms
        value = np.maximum(actual[x[1]>.1][h],0.).sum(dtype='d')/mass
        errors.update(ratio=abs(float(value)-limits.retained(z,fixed)),endpoint=endpoint)
    require(all(np.isfinite(v) and v<=TOL for v in errors.values()),'Fixed gradient check failed')
    return errors


def evaluate(x,net,p,archive,fixed=None):
    require(x.shape==(10,64,64,64) and x.dtype==np.float32 and
            (archive is None or archive.shape==x.shape[-3:]),'Unexpected input')
    modes,_,called = x4.calculate(x,net,p,archive)
    d,factor,checks = x5.reconstruct(x,net,modes,called)
    sign = 1. if called else -1.
    mask = x[1]>.1
    old = modes['original']['field'][mask]*sign
    base = modes['foreground']['field'][mask]*sign
    metrics,line = x5.assess(old,base,sign*d[:,mask],factor)
    terms = coefficients(modes,mask,called,d)
    require((terms is not None)==(line is not None),'Changed eligibility')
    data = dict(metrics=metrics,line=line,checks=checks,z=terms[0] if terms is not None else None)
    if fixed is not None:
        data['fixed_errors'] = checked(x,net,modes,d,called,fixed,terms)
    return data


def grouping(rows):
    """Build one equally weighted block per person. Include all eligible visits."""
    blocks = defaultdict(list)
    for r in rows:
        if r.get('z') is not None:
            blocks[r['person']].append(limits.validate(r['z']))
    return [blocks[p] for p in sorted(blocks)]


def normalized(blocks):
    require(blocks and all(len(block)>0 for block in blocks),'No eligible support')
    return np.concatenate([x/(len(blocks)*len(block)) for block in blocks for x in block],axis=1)


def ratios(blocks,w):
    return np.array([float(np.mean([limits.retained(x,w) for x in block])) for block in blocks])


def verify(rows,prior):
    require(rows and x5.summarize(rows)==prior,'Different X5 results or denominators')
    active = [r for r in rows if 'metrics' in r]
    eligible = [r for r in active if r.get('z') is not None]
    require(len(active)==prior['usable'] and len(eligible)==prior['eligible'] and
            len(grouping(rows))==prior['eligible_people'],'Unmatched X6 eligibility')
    return {k:prior[k] for k in ('people','acquired','usable','usable_people','eligible','eligible_people')}


def fixed_checks(rows):
    errors = [r['fixed_errors'] for r in rows if 'metrics' in r]
    keys = sorted(set().union(*(set(e) for e in errors)))
    return {k:max(e[k] for e in errors if k in e) for k in keys}


def estimate(rows,flow,fixed=None):
    blocks = grouping(rows)
    if not blocks:
        require(fixed is not None,'Cannot fix a reference without validation maps')
        return dict(**flow,positions=0,optimum=None,fixed=None)
    z = normalized(blocks)
    best = limits.solve(z)
    loc = ratios(blocks,best['choice'])
    require(abs(float(loc.mean())-best['achieved'])<=TOL,'Inconsistent person weighting')
    result = dict(**flow,positions=z.shape[1],optimum=best,fixed=None)
    if fixed is None:
        result['demonstration'] = {k:limits.retained(z,w) for k,w in CONTROL.items()}
        return result
    samples = {k:ratios(blocks,w) for k,w in {**CONTROL,'locked':fixed}.items()}
    for k in CONTROL:
        samples['locked_minus_'+k] = samples['locked']-samples[k]
    for item in samples.values():
        require(np.isfinite(item).all() and len(item)==flow['eligible_people'],'Mismatched rows')
    overall = float(samples['locked'].mean())
    require(overall+TOL>=best['lower'] and abs(overall-limits.retained(z,fixed))<=TOL,
            'Locked estimate outside bounds')
    result.update(fixed={k:xi.summary(v) for k,v in samples.items()},
                  excess=[max(0.,overall-best[k]) for k in ('upper','lower')])
    return result


def subject_source(root,key):
    name = root/'reference-bounds'/(key+'.json')
    data = read(name)
    require(data['id']=='WHV-X5' and data['source']==key and data['signature']==x5.identity(root,key),
            'Invalid X5 source')
    return data['summary'],digest(name)


def identity(root,key):
    _,parent = subject_source(root,key)
    plan = Path(__file__).resolve().parents[2]/'docs/whole-volume/reference-retention.md'
    info = dict(study=METHOD,source=key,parent=parent,method=digest(Path(__file__)),
                protocol=digest(plan),calculation=digest(Path(limits.__file__)))
    if key!='bridge':
        info['selection'] = verified_choice(root)[1]
    return info


def verified_choice(root):
    path = root/ROOT/'bridge.json'
    receipt = root/'retention-reference.sha256'
    signature = digest(path)
    require(not path.is_symlink() and not receipt.is_symlink() and receipt.is_file() and
            signature==receipt.read_text().strip(),'Missing or changed frozen reference')
    doc = read(path)
    require(doc['signature']==identity(root,'bridge') and doc['summary']['eligible']==11 and
            doc['summary']['optimum']['gap']<=limits.WIDTH,'Unverified reference')
    return limits.cube(doc['summary']['optimum']['choice']),signature


def source_check(root,key):
    record = read(root/ROOT/(key+'.json'))
    require(record['signature']==identity(root,key),'Different X6 computation')
    return record['summary']


def run(root,key):
    require(key in x4.STUDIES,'Invalid sample')
    folder = root/ROOT
    private(folder)
    original = identity(root,key)
    prior = subject_source(root,key)[0]
    fixed = None if key=='bridge' else verified_choice(root)[0]
    lock = freeze.verify_lock(root/'tensors',root/'run')
    require(lock['candidate']=='E' and x4.REGIONS==N,'Different model')
    torch.set_num_threads(dict(bridge=4,harmony=3,motion=2)[key])
    net = inference.Ensemble.load(root/'run/frozen/E.pt',lock['arms']['E']['sha256'])
    generator = dict(bridge=x4.bridge,harmony=x4.harmony,motion=x4.motion)[key]
    rows = []
    for person,condition,x,p,stored in generator(root):
        entry = dict(person=person,condition=condition)
        if x is not None:
            entry.update(evaluate(x,net,p,stored,fixed))
        rows.append(entry)
        if len(rows)%10==0:
            print('X6',key,len(rows),'records',flush=True)
    if key=='motion':
        conditions = x4.motion_transfer.CONDITIONS
        parts = {k:[r for r in rows if r['condition']==k] for k in conditions}
        require(sum(map(len,parts.values()))==len(rows)==436 and len(parts['standard'])==148,
                'Unmatched motion visits')
        flow = {k:verify(parts[k],prior[k]) for k in conditions}
        result = {k:estimate(parts[k],flow[k],fixed) for k in conditions}
    else:
        flow = verify(rows,prior)
        result = estimate(rows,flow,fixed)
    if key=='bridge':
        require(len(rows)==result['eligible']==11,'Incomplete development sample')
        choice = result['optimum']['choice']
        for r,(person,condition,x,p,stored) in zip(rows,generator(root),strict=True):
            fresh = evaluate(x,net,p,stored,choice)
            require((r['person'],r['condition'])==(person,condition) and
                    np.array_equal(r['z'],fresh['z']),'Different development replay')
            r['fixed_errors'] = fresh['fixed_errors']
    errors = fixed_checks(rows)
    require(identity(root,key)==original and lock==freeze.verify_lock(root/'tensors',root/'run'),
            'Study inputs changed')
    x5.save(folder/(key+'.json'),dict(signature=original,summary=result,direct=errors))
    print('Verified X6',key,len(rows),'observations',flush=True)


def combine(root):
    parts = {k:source_check(root,k) for k in x4.STUDIES}
    summary = dict(study=METHOD,summary=parts,reference=verified_choice(root)[1],
                   reports={k:digest(root/ROOT/(k+'.json')) for k in x4.STUDIES})
    x5.save(root/ROOT/'summary.json',summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('source',choices=(*x4.STUDIES,'combine'))
    params = parser.parse_args()
    if params.source=='combine':
        combine(params.root)
    else:
        run(params.root,params.source)
