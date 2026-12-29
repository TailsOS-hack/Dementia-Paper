"""WHV-X4. Compare alternate terminal feature tensors of the frozen E ensemble.

The sign, comparison mask, interpolation and decision rule match the study.
No fitted weights or viewer outputs are modified. All records stay private.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np
import torch
from torch.nn import functional as F

from cortex import inference,networks
from cortex.study import attribution as xi,fit,freeze,harmony_evaluate,harmony_prepare
from cortex.study import motion_score,motion_transfer,quality_holdout
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

REFERENCE = ('uniform','foreground','tissue')
MODES = ('original','scale',*REFERENCE)
LIMIT = dict(stored_score=1e-6,stored_map=1e-6,logit=1e-5,score=1e-6,field=1e-6,
             identity=1e-9,projection=1e-9,scale=1e-9)
REGIONS = 8
WIDTH = networks.WIDTH
STUDIES = ('bridge','harmony','motion')


def transform(raw,occupied,mean,mode):
    """An alternate final feature layer. The spatial mean of every g is one."""
    require(mode in MODES and raw.ndim==5 and raw.shape[:2]==(1,WIDTH+REGIONS) and
            occupied.shape==raw[:,:1].shape and mean.shape==(REGIONS,) and
            occupied.mean()>0 and occupied.min()>=0 and raw[:,WIDTH:].min()>=0 and
            all(torch.isfinite(t).all() for t in (raw,occupied,mean)),'Wrong terminal inputs')
    scale = torch.ones(raw.shape[1],dtype=raw.dtype)
    fallback = 0
    if mode=='scale':
        scale = torch.linspace(.25,4.,raw.shape[1],dtype=raw.dtype)
        result = raw*scale.view(1,-1,1,1,1)
    elif mode in REFERENCE:
        tissues = raw[:,WIDTH:]
        g = torch.ones_like(occupied) if mode=='uniform' else occupied/occupied.mean()
        if mode=='tissue':
            mass = tissues.mean((2,3,4),keepdim=True)
            fallback = int((mass<=xi.EPS).sum())
            g = torch.where(mass>xi.EPS,tissues/mass.clamp_min(xi.EPS),g)
        require(float((g.mean((2,3,4))-1.).abs().max())<=1e-12,'Incorrect reference normalization')
        centered = tissues-mean.view(1,-1,1,1,1)*g
        result = torch.cat((raw[:,:WIDTH],centered),1)
    else:
        result = raw
    return result.detach().requires_grad_(True),scale,fallback


def explain(mode,activations,occupied,net,size):
    """Differentiate a separately constructed readout for each terminal representation."""
    layers,values,terms,bias,fallbacks = [],[],[],[],[]
    for base,model in zip(activations,net.models,strict=True):
        mean = model.centre.double()
        layer,scale,missing = transform(base,occupied,mean,mode)
        pooled = layer.mean((2,3,4))[0]/scale
        ratio = pooled[WIDTH:] if mode in REFERENCE else pooled[WIDTH:]-mean
        coefficient = model.regional.weight[0].detach().double()/model.spread.double()
        term = coefficient*ratio
        b = model.fc.bias[0].detach().double()
        spatial = torch.dot(pooled[:WIDTH],model.fc.weight[0].detach().double())
        values.append((spatial+b+term.sum()).reshape(1))
        layers.append(layer)
        terms.append(term.detach())
        bias.append(b)
        fallbacks.append(missing)
    p = networks.score(values,net.slope,net.offset)
    grads = torch.autograd.grad(p[0],layers)
    projs,maps = [],[]
    factor = p.detach()[0]*(1-p.detach()[0])*net.slope/len(layers)
    require(factor>0 and len(layers)==3 and len(set(fallbacks))==1,'Undefined derivative or channels')
    for layer,grad in zip(layers,grads,strict=True):
        field = inference.to_grid('E',layer.detach(),grad,size)
        maps.append(field)
        integral = (layer.detach()*grad.mean((2,3,4),keepdim=True)).sum((2,3,4))[0]/factor
        projs.append(integral)
    projected = torch.stack(projs)
    components = torch.stack(terms)
    logits = torch.cat(values).detach()
    image = torch.stack(maps).sum(0)
    require(all(torch.isfinite(x).all() for x in (logits,image,components,projected,p)),
            'Nonfinite decomposition')
    if mode in REFERENCE:
        error = max(float((projected[:,WIDTH:]-components).abs().max()),
                    float((projected.sum(1)+torch.stack(bias)-logits).abs().max()))
    else:
        error = 0.
    return dict(logits=logits.numpy(),p=float(p.detach()[0]),field=image.numpy(),
                original=projected[:,WIDTH:].mean(0).numpy(),terms=components.mean(0).numpy(),
                missing=fallbacks[0],projection=error)


def validate(errors,unchanged):
    require(unchanged and set(errors)==set(LIMIT) and all(np.isfinite(v) and
            0<=v<=LIMIT[k] for k,v in errors.items()),'Reference field parity failure')


def calculate(x,net,recorded,archive=None):
    """Start from the same people, image tensors, computation settings and weights."""
    require(net.arm=='E' and x.ndim==4 and x.shape[0]==10 and np.isfinite(x).all() and
            np.isfinite(recorded) and 0<=recorded<=1,'Invalid original input')
    original = net.explain(x)
    batch = torch.as_tensor(x,dtype=torch.float32)[None]
    with torch.no_grad():
        activations = [m(batch,capture=True)[1].double() for m in net.models]
        occ = F.avg_pool3d(batch[:,1:2].double(),4)
    all_modes = {k:explain(k,activations,occ,net,x.shape[-3:]) for k in MODES}
    base = all_modes['original']
    errors = dict(stored_score=abs(original.probability-recorded),
                  stored_map=0. if archive is None else float(np.max(abs(original.signed-archive))),
                  logit=max(float(np.max(abs(v['logits']-original.raw))) for v in all_modes.values()),
                  score=max(abs(v['p']-original.probability) for v in all_modes.values()),
                  field=float(np.max(abs(base['field']-original.signed))),
                  identity=max(float(np.max(abs(v['logits']-base['logits']))) for v in all_modes.values()),
                  projection=max(v['projection'] for v in all_modes.values()),
                  scale=float(np.max(abs(base['field']-all_modes['scale']['field']))))
    unchanged = original.called_ad==(recorded>=net.threshold) and all(
        (s['p']>=net.threshold)==original.called_ad for s in all_modes.values())
    validate(errors,unchanged)
    return all_modes,errors,original.called_ad


def compare(modes,mask,predicted):
    """Compute one set of measurements per acquisition. Do not count voxels as cases."""
    v = modes['original']
    ref = v['field']
    require(mask.dtype==bool and mask.any() and ref.shape==mask.shape,'No foreground')
    target = 1. if predicted else -1.
    data = {}
    for k in ('original',*REFERENCE):
        field = modes[k]['field']
        pos = np.maximum(field,0.)
        full = float(pos.sum())
        data[k+'_outside'] = float(pos[~mask].sum()/full) if full>xi.EPS else None
        first = field[mask]
        data[k+'_eligible'] = int(xi.top(first) is not None)
        data[k+'_predicted_eligible'] = int(xi.top(target*first) is not None)
        if k=='original':
            continue
        data[k+'_rank'] = xi.signed_rank(ref[mask],first)
        data[k+'_dice'] = xi.dice(xi.top(ref[mask]),xi.top(first))
        data[k+'_predicted_dice'] = xi.dice(xi.top(target*ref[mask]),xi.top(target*first))
        data[k+'_sign_change'] = float((np.sign(ref[mask])!=np.sign(first)).mean())
    a,b = data['foreground_rank'],data['uniform_rank']
    data['rank_shift'] = (a-b if a is not None and b is not None else None)
    terms,raw = v['terms'],v['original']
    eligible = (np.abs(terms)>=1e-5)&(np.abs(raw)>=1e-5)
    data.update(terms=int(eligible.sum()),opposite=int(((terms*raw<0)&eligible).sum()),
                positive_hidden=int(((terms>0)&(raw<0)&eligible).sum()),missing=modes['tissue']['missing'])
    return data


def summarize(rows):
    """All included acquisitions per person, then one equally weighted mean per person."""
    ok = [r for r in rows if 'metrics' in r]
    everyone = sorted({r['person'] for r in rows})
    repeats = defaultdict(list)
    for r in ok:
        repeats[r['person']].append(r['metrics'])
    out = dict(people=len(everyone),acquired=len(rows),usable=len(ok),excluded=len(rows)-len(ok),
               usable_people=len(repeats))
    if not ok:
        return out
    keys = set(ok[0]['metrics'])
    require(all(keys==set(r['metrics']) for r in ok),'Inconsistent measures')
    def pooled(person,k):
        vals = [f[k] for f in repeats.get(person,[]) if f[k] is not None]
        return float(np.mean(vals)) if vals else None
    out['estimates'] = {k:xi.summary([pooled(p,k) for p in everyone]) for k in sorted(keys)}
    out['counts'] = {k:int(sum(r['metrics'][k] for r in ok)) for k in sorted(keys)
                     if k.endswith('_eligible') or k in ('terms','opposite','positive_hidden','missing')}
    out['defined'] = {k:sum(r['metrics'][k] is not None for r in ok) for k in sorted(keys)}
    out['maximum'] = {k:max(r['checks'][k] for r in ok) for k in LIMIT}
    return out


def paired(rows,condition):
    """Keep the motion and standard acquisitions linked, including failures."""
    visits = defaultdict(dict)
    for row in rows:
        person,kind = row['person'],row['condition']
        require(kind not in visits[person],'Duplicate person and condition')
        visits[person][kind] = row.get('metrics',{})
    require(all('standard' in v for v in visits.values()),'Missing standard acquisition')
    both = [v for v in visits.values() if v.get(condition) and v['standard']]
    keys = sorted(k for k in (both[0]['standard'] if both else {}) if k.endswith(
        ('_rank','_eligible','_dice','_outside','_sign_change')))
    out = dict(people=len(visits),acquired=sum(condition in v for v in visits.values()),both=len(both))
    for k in keys:
        values = [(v[condition][k],v['standard'][k]) for v in both]
        out[k] = xi.summary([a-b if a is not None and b is not None else None for a,b in values])
    return out


def bridge(root):
    study = read(root/'report/validation.json')
    require(study['lock']==digest(root/'run/lock.json') and study['candidate']=='E',
            'Wrong validation source')
    group = [(i,r) for i,r in enumerate(fit.manifest(root/'tensors')) if r['split']=='val']
    require(len(group)==11,'Incorrect validation denominator')
    for j,((i,r),p) in enumerate(zip(group,study['models']['E']['probabilities'],strict=True)):
        with fit.load_array(root/'tensors',i,r) as ar:
            x = ar['x']
        with np.load(root/'report/attribution'/f'E_{j:02}.npz',allow_pickle=False) as ar:
            field = ar['signed']
        yield j,'validation',x,p,field


def harmony(root):
    meta = root/'harmony-tensors/index.json'
    stamp = read(root/'repeats/summary.json')['signature']
    require(stamp['cohort']==digest(meta) and stamp['selection']==digest(root/'run/lock.json') and
            stamp['arm']=='E' and stamp['method']==digest(Path(harmony_evaluate.__file__)),
            'Different R1 study')
    people = {}
    rows = read(meta)['scans']
    reports = read(root/'repeats/records.json')['acquisitions']
    cohort = harmony_prepare.audit(root/'harmony')
    require(len(rows)==165,'Wrong repeat count')
    for i,(item,row,record) in enumerate(zip(cohort,rows,reports,strict=True)):
        require(all(row[k]==v for k,v in item.items()) and all(record[k]==v for k,v in row.items()),
                'Unmatched repeat')
        p = people.setdefault(row['participant'],len(people))
        if not row['accepted']:
            yield p,'repeat',None,None,None
            continue
        file = root/'harmony-tensors'/f'{i:03}.npz'
        require(digest(file)==row['hash'],'Unverified repeat tensor')
        with np.load(file,allow_pickle=False) as ar:
            x = ar['x']
        yield p,'repeat',x,record['p'],None
    require(len(people)==20,'Inconsistent participant count')


def motion(root):
    path = root/'motion-scores'
    index = read(path/'index.json')
    require(index['method']==motion_score.signature(root) and len(index['rows'])==436,'Different R2 study')
    cohort = quality_holdout.audit(root)
    people = {}
    for i,(raw,row) in enumerate(zip(cohort,index['rows'],strict=True)):
        require(raw['digest']==row['digest'] and row['i']==i and read(path/f'{i:03}.json')==row and
                raw['condition'] in motion_transfer.CONDITIONS,'Unmatched motion acquisition')
        p = people.setdefault(raw['participant'],len(people))
        if not row['explained']:
            yield p,raw['condition'],None,None,None
            continue
        x = motion_transfer.archive(path,row)
        with np.load(path/f'{i:03}.npz',allow_pickle=False) as ar:
            field = ar['signed']
        yield p,raw['condition'],x,row['p'],field
    require(len(people)==148,'Inconsistent motion participant count')


def identity(root,key):
    inputs = {'bridge':['report/validation.json','precision/summary.json'],
              'harmony':['repeats/summary.json','repeats/records.json','harmony-tensors/index.json'],
              'motion':['motion-scores/index.json']}[key]
    return dict(method=digest(Path(__file__)),metrics=digest(Path(xi.__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (inference,networks,motion_transfer,harmony_evaluate)},
                pilot=digest(root/'run/lock.json'),inputs={f:digest(root/f) for f in inputs},
                plan=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/reference-fields.md'))


def run(root,key):
    require(key in STUDIES,'Wrong sample')
    path = root/'reference-fields'
    private(path)
    stamp = identity(root,key)
    torch.set_num_threads(dict(bridge=4,harmony=3,motion=2)[key])
    lock = freeze.verify_lock(root/'tensors',root/'run')
    require(lock['candidate']=='E','Wrong model')
    net = inference.Ensemble.load(root/'run/frozen/E.pt',lock['arms']['E']['sha256'])
    inputs = dict(bridge=bridge,harmony=harmony,motion=motion)[key]
    cases = []
    for person,condition,x,p,stored in inputs(root):
        entry = dict(person=person,condition=condition)
        if x is not None:
            require(x.shape==(10,64,64,64) and x.dtype==np.float32 and
                    (stored is None or stored.shape==x.shape[-3:]),'Unexpected archived array')
            modes,checks,called = calculate(x,net,p,stored)
            entry.update(metrics=compare(modes,x[1]>.1,called),checks=checks)
            del modes
        cases.append(entry)
        if len(cases)%10==0:
            print('X4',key,len(cases),'records',flush=True)
    if key=='motion':
        conditions = motion_transfer.CONDITIONS
        require(sum(r['condition']=='standard' for r in cases)==148,'Missing standard denominator')
        out = {c:summarize([r for r in cases if r['condition']==c]) for c in conditions}
        out['paired'] = {c:paired(cases,c) for c in conditions[1:]}
    else:
        out = summarize(cases)
        if key=='bridge':
            original = read(root/'precision/summary.json')['summary']['val']
            require(original['permitted'] and out['usable']==original['n']==11,'Bridge unavailable')
            out['bridge'] = {k:dict(original=original['estimates'][k]['mean'],
                                      repeat=out['estimates'][k]['mean'])
                             for k in ('foreground_rank','foreground_dice','uniform_dice','original_outside')}
    require(stamp==identity(root,key) and lock==freeze.verify_lock(root/'tensors',root/'run'),
            'Input changed while processing')
    write_json(path/(key+'.json'),dict(id='WHV-X4',source=key,signature=stamp,summary=out))
    print('Completed',key,len(cases),'input records')


def combine(root):
    out = root/'reference-fields'
    summary = {}
    for k in STUDIES:
        record = read(out/(k+'.json'))
        require(record['id']=='WHV-X4' and record['source']==k and record['signature']==identity(root,k),
                'Incompatible source summaries')
        summary[k] = record['summary']
    write_json(out/'summary.json',dict(id='WHV-X4',method=digest(Path(__file__)),limits=LIMIT,summary=summary,
               sources={k:digest(out/(k+'.json')) for k in STUDIES}))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('sample',choices=(*STUDIES,'combine'))
    args = cli.parse_args()
    if args.sample=='combine':
        combine(args.root)
    else:
        run(args.root,args.sample)
