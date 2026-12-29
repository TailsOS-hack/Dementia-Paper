"""Clean WHV-T1 replay and score-specific gradients on the 5 × 6 × 5 layer."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import spearmanr

from cortex.study import transfer_encoder as enc,transfer_cache as cache,transfer_fit as heads
from cortex.study import attribution as xi,fit,paired_stats as stats
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

ARMS = ('E',*heads.ARMS)
CONTRASTS = (('K','K0'),('K','E'),('L','K'),('L','E'))


def ordinary(fields,model,role):
    return {a:heads.output(*heads.select(model,a,role),heads.descriptor(fields,a))[1] for a in heads.ARMS}


def gradient(cube,head,cal,reference):
    actual,score = heads.output(head,cal,cube.mean((1,2,3)))
    x = torch.tensor(cube,dtype=torch.float64,requires_grad=True)
    scale,center,w = [torch.tensor(head[n],dtype=x.dtype) for n in ('scale','center','weight')]
    z = (x.mean((1,2,3))-center)/scale
    raw = torch.dot(w,z)+head['offset']
    p = torch.sigmoid(raw*cal['slope']+cal['offset'])
    dp, = torch.autograd.grad(p,x)
    alpha = dp.mean((1,2,3))
    field = torch.einsum('i,ijkl->jkl',alpha,x.detach())
    expected = score*(1.-score)*cal['slope']*np.einsum(
        'i,ijkl->jkl',np.array(head['weight'])/head['scale'],cube,optimize=False)/np.prod(enc.FINAL)
    call = score>=cal['threshold']
    checks = dict(logit=abs(float(raw.detach())-actual),
                  score=max(abs(float(p.detach())-score),abs(score-reference)),
                  analytical=float(np.max(abs(expected-field.numpy()))))
    require(checks['logit']<=1e-8 and checks['score']<=1e-6 and checks['analytical']<=1e-9 and
            (float(p.detach())>=cal['threshold'])==call==(reference>=cal['threshold']) and
            torch.isfinite(field).all(),'Inconsistent transfer explanation')
    # Five stride-two pools have centers 15.5+32*i. No interpolation between people.
    lifted = F.interpolate(field[None,None],size=enc.SIZE,mode='trilinear',align_corners=False)
    return lifted[0,0].numpy(),checks


def support(field,mask,called):
    require(field.shape==mask.shape and mask.dtype==bool and mask.any() and np.isfinite(field).all(),
            'Invalid support')
    x = field[mask]
    result = dict(signed_mean=float(x.mean()),negative_fraction=float((x < -xi.EPS).mean()),
                  near_zero_fraction=float((np.abs(x)<=xi.EPS).mean()))
    for k,sign in (('AD',1),('called',1 if called else -1)):
        raw = np.maximum(sign*field,0.)
        pos = raw[mask]
        total = float(raw.sum(dtype='d'))
        valid = bool(np.ptp(pos)>xi.EPS and np.max(pos)>xi.EPS)
        # Same eligibility criterion as xi.top. No index is needed for a support count.
        enough = bool(np.ptp(x)>xi.EPS and np.count_nonzero(pos>xi.EPS)>=int(np.ceil(.10*len(x))))
        result.update({k+'_positive':int(valid),k+'_decile':int(enough),
                       k+'_fraction':float((pos>xi.EPS).mean()),
                       k+'_outside':float(raw[~mask].sum(dtype='d')/total) if total>xi.EPS else None})
    return result


def metrics(y,values,reps=10000):
    require(set(values)==set(ARMS),'Missing reference or transfer estimate')
    groups = stats.draws(y,reps)
    models = {}
    for k,(p,t) in values.items():
        r = stats.details(y,p,t)
        r['balanced_interval'] = stats.summarize(stats.predictions(y,p,t)[-1],groups,True)['ci']
        models[k] = r
    contrasts = {a+'_'+b:stats.comparison(y,values[a],values[b],groups) for a,b in CONTRASTS}
    return dict(models=models,contrasts=contrasts)


def age_association(age,score):
    x,y = np.array(age,dtype='d'),np.array(score,dtype='d')
    require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),'Unpaired age data')
    rho = float(spearmanr(x,y).statistic) if len(y)>=3 and min(np.ptp(x),np.ptp(y))>0 else None
    return dict(n=len(x),rank=rho)


def anatomy_summary(maps):
    return {a:{k:xi.summary([m[a][k] for m in maps]) for k in maps[0][a]} for a in heads.ARMS}


def cohort(root,model,p2,group):
    entries = cache.inspect(root,group)
    roster = fit.manifest(root/'tensors')
    y = np.array([roster[r['i']]['y'] for r in entries])
    age = np.array([roster[r['i']]['age'] for r in entries])
    train = group=='train'
    if train:
        e = p2['models']['E']
        reference = (e['probability'],e['thresholds'])
    else:
        report = read(root/'report/validation.json')
        require(report['lock']==digest(root/'run/lock.json'),'Unverified historical reference')
        e = report['models']['E']
        reference = (e['probabilities'],[e['results']['threshold']]*len(entries))
    data,measures,errors = [],[],[]
    for j,r in enumerate(entries):
        case = cache.load(root,group,r)
        role = model['roles'][j] if train else -1
        predictions = ordinary(case,model,role)
        maps,cuts = {},{}
        for a in heads.ARMS:
            head,cal = heads.select(model,a,role)
            cuts[a] = cal['threshold']
            if train:
                original = model['models'][a]['nested']
                require(original['thresholds'][j]==cal['threshold'] and
                        abs(original['probability'][j]-predictions[a])<=1e-10 and
                        (original['probability'][j]>=cuts[a])==(predictions[a]>=cuts[a]),
                        'Nested score changed')
                predictions[a] = original['probability'][j]
            field,check = gradient(heads.cube(case,a),head,cal,predictions[a])
            maps[a] = support(field,case['mask'],predictions[a]>=cuts[a])
            errors.append(check)
            del field
        measures.append(maps)
        data.append(dict(i=r['i'],role=role,scores=predictions,thresholds=cuts))
        print('T1 explanations',group,j+1,'of',len(entries),flush=True)
    v = {a:([r['scores'][a] for r in data],[r['thresholds'][a] for r in data]) for a in heads.ARMS}
    v['E'] = reference
    result = metrics(y,v)
    result['support'] = anatomy_summary(measures)
    result['checks'] = {k:max(e[k] for e in errors) for k in errors[0]}
    result['spacing'] = np.percentile([r['spacing'] for r in entries],[0,50,100],axis=0).tolist()
    result['coverage'] = {k:sum(r['coverage'][k] for r in entries) for k in ('acquired','brain','covered')}
    result['largest_mass_error'] = max(r['relative_mass_error'] for r in entries)
    if train:
        result['age'] = {a:{name:age_association(age[y==g],np.array(p)[y==g])
                            for g,name in enumerate(('CN','AD'))} for a,(p,t) in v.items()}
    return result,data


def run(root):
    torch.set_num_threads(2)
    out = root/'transfer/results'
    private(out)
    model = heads.verify(root)
    p2 = read(root/'p2/lock.json')
    records,summary = {},{}
    for group in ('train','val'):
        summary[group],records[group] = cohort(root,model,p2,group)
    require(model==heads.verify(root),'Transfer seal changed')
    write_json(out/'clean-records.json',records)
    write_json(out/'clean.json',dict(study='WHV-T1',summary=summary,method=digest(Path(__file__)),
               lock=digest(out.parent/'lock.json'),records=digest(out/'clean-records.json'),
               validation=digest(out.parent/'val/index.json')))
    print('Clean transfer audit complete.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
