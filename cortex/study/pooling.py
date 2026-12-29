"""WHV-S2. Decompose the axial coverage contrast on frozen ensembles."""
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import torch
from scipy.special import expit
from cortex import networks
from cortex.study import fit,freeze,paired_fit,paired_seal as seal,paired_stats as stats
from cortex.study.prepare import require,digest
from cortex.study.cache import private,write_json
from cortex.study.overlap import read

NORMAL = {'A':'9','B':'64'}
POOLS = ('9','64','nonempty','area')


def pool(plane,mass):
    """N x 64 matrices of additive slice logits (including bias) and occupied area."""
    plane,mass = np.asarray(plane,'d'),np.asarray(mass,'d')
    require(plane.ndim==2 and plane.shape==mass.shape and plane.shape[1]==64 and
            np.isfinite(plane).all() and np.isfinite(mass).all() and
            (mass>=0).all() and (mass.sum(1)>0).all(),'Incomplete or empty stack')
    return {'9':plane[:,networks.SPARSE].mean(1),'64':plane.mean(1),
            'nonempty':(plane*(mass>0)).sum(1)/(mass>0).sum(1),
            'area':(plane*mass).sum(1)/mass.sum(1)}


@torch.no_grad()
def plane_scores(model,x):
    """Use all positions, even for A. Keep the nonlinear encoder frozen."""
    require(model.arm in NORMAL and x.ndim==5 and x.shape[1:3]==(1,64) and
            torch.isfinite(x).all() and not model.training,'Expected a frozen axial model')
    features = model.encoder(x.flatten(0,2).unsqueeze(1))
    return model.fc(features.mean((-1,-2))).reshape(len(x),64).double().numpy()


def decompose(a9,a64,b9,b64,groups):
    """Symmetric allocation of the interaction on the balanced accuracy scale."""
    a9,a64,b9,b64 = [np.asarray(v,'d') for v in (a9,a64,b9,b64)]
    require(all(z.shape==a9.shape and z.ndim==1 and np.isin(z,[0,1]).all()
                for z in (a9,a64,b9,b64)),'Missing or unpaired decisions')
    v = dict(pooling=((a64-a9)+(b64-b9))/2,training=((b9-a9)+(b64-a64))/2,
             interaction=(b64-b9)-(a64-a9),total=b64-a9,
             pool_in_A=a64-a9,pool_in_B=b64-b9,train_at_9=b9-a9,train_at_64=b64-a64)
    require(np.array_equal(v['pooling']+v['training'],v['total']),'Nonadditive components')
    return {k:stats.summarize(z,groups,True) for k,z in v.items()}


def report(y,series,reps=10000):
    groups = stats.draws(y,reps)
    details,changes,calls = {},{},{}
    for k,v in series.items():
        if v is None:
            details[k] = None
            continue
        ref = series[k[0]+NORMAL[k[0]]]
        r = stats.details(y,*v)
        hit = stats.predictions(y,*v)[-1]
        r['balanced_interval'] = stats.summarize(hit,groups,True)['ci']
        details[k] = r
        calls[k] = hit
        if v is not ref:
            delta = stats.comparison(y,v,ref,groups)
            delta.update(absolute=stats.summarize(np.abs(v[0]-ref[0]),groups),
                         changes=int(np.count_nonzero((v[0]>=v[1])!=(ref[0]>=ref[1]))))
            changes[k] = delta
    order = ('A9','A64','B9','B64')
    components = decompose(*(calls[k] for k in order),groups) if all(k in calls for k in order) else None
    return dict(models=details,within=changes,components=components)


def inputs(root,split):
    rows = fit.manifest(root/'tensors')
    intensity,mass,y = [],[],[]
    for i,row in enumerate(rows):
        if row['split']==split:
            with fit.load_array(root/'tensors',i,row) as a:
                x = a['x']
            require(x.shape==(10,64,64,64),'Input grid mismatch')
            intensity.append(x[:1].copy())
            mass.append(x[1].sum((1,2),dtype='d'))
            y.append(row['y'])
    return torch.from_numpy(np.stack(intensity)),np.stack(mass),np.asarray(y)


def scores(root,arm,omit,proof,study,data,old):
    x,area,_ = data
    kept = (np.flatnonzero(np.isin(study['roles'],omit)) if omit else np.arange(len(x)))
    rows = []
    errors = []
    for j,seed in enumerate(networks.SEEDS):
        if len(omit)==2:
            key = paired_fit.name(omit,seed)
            folder = root/'p2'/arm
            rec = study['fits'][arm][key]
            expected = rec['record']
        else:
            key = ('fold'+str(omit[0]) if omit else 'refit')+'_'+str(seed)
            folder = root/'run'/arm
            expected = proof['arms'][arm]['records'][key]
        file = folder/(key+'.json')
        state = folder/(key+'.pt')
        require(digest(file)==expected,'Run identity changed')
        entry = read(file)
        require(entry['seed']==seed and entry['arm']==arm and entry['model_hash']==digest(state)
                and (not omit or entry['excluded_ids']==kept.tolist()),'Unexpected checkpoint or omission')
        net = networks.make_model(arm).eval()
        net.load_state_dict(torch.load(state,map_location='cpu',weights_only=True),strict=True)
        reference = (np.asarray(entry['excluded_logits']) if omit else
                     np.asarray(old['models'][arm]['logits'])[:,j])
        pred = np.vstack([plane_scores(net,x[g]) for g in np.array_split(kept,(len(kept)+3)//4)])
        check = pool(pred,area[kept])[NORMAL[arm]]
        errors.append(float(np.abs(reference-check).max()))
        rows.append(pred)
    require(max(errors)<=1e-5,'Case logit differs from stored fit')
    return kept,np.mean(rows,0),max(errors)


def apply(arm,mode,values,final,proof,study,old):
    """Score one fixed pool with the original threshold for this training arm."""
    original = NORMAL[arm]==mode
    roles = np.array(study['roles'])
    model = study['models'][arm]
    t = np.array(model['thresholds'])
    cal = proof['arms'][arm]['calibration']
    tv = np.full(len(final),cal['threshold'])
    o = np.full(len(roles),np.nan)
    for i in range(4):
        cur = model['folds'][str(i)]['calibration']
        require(np.all(t[roles==i]==cur['threshold']),'Inconsistent threshold')
        o[roles==i] = expit(cur['slope']*values[roles==i]+cur['offset'])
    v = expit(cal['slope']*final+cal['offset'])
    e = 0.
    if original:
        for a,b,th in ((o,model['probability'],t),(v,old['models'][arm]['probabilities'],tv)):
            e = max(e,float(np.max(np.abs(a-b))))
            require(e<=1e-6 and np.array_equal(a>=th,np.asarray(b)>=th),'Original score changed')
            a[:] = b
    return (o,t),(v,tv),e


def recalibrate(y,roles,outer,pairs,val):
    """Use a separate calibration in each outer fold and never fit on historical validation."""
    def maybe(fun,*args):
        try:
            return fun(*args)
        except ValueError as err:
            if str(err) not in ('Flat calibration scores','Both classes and varying scores required.'):
                raise
            return None
    out = maybe(seal.nested,y,roles,outer,pairs)
    recal = maybe(seal.calibrate,y,outer)
    nested = None if out is None else tuple(np.asarray(out[k]) for k in ('probability','thresholds'))
    if recal is None:
        return nested,None
    cal = recal[0]
    return nested,(expit(cal['slope']*val+cal['offset']),np.full(len(val),cal['threshold']))


def run(root):
    out = root/'pooling'
    private(out)
    torch.set_num_threads(2)
    study = seal.verify(root,root/'p2')
    proof = freeze.verify_lock(root/'tensors',root/'run')
    old = read(root/'report/validation.json')
    require(old['lock']==digest(root/'run/lock.json'),'Wrong historical validation')
    data = {s:inputs(root,s) for s in ('train','val')}
    _,area,y = data['train']
    roles = np.asarray(study['roles'])
    require(np.array_equal(roles,fit.split_folds(y)),'Original folds changed')
    fixed,calibrated = ({s:{} for s in data} for _ in range(2))
    errors = dict(score=0.,logit=0.)
    for arm in NORMAL:
        z = np.full_like(area,np.nan)
        inner = {k:{} for k in POOLS}
        for pair in paired_fit.PAIRS+paired_fit.EXTRA:
            group = data['train' if pair else 'val']
            ids,planes,diff = scores(root,arm,pair,proof,study,group,old)
            errors['logit'] = max(errors['logit'],diff)
            if len(pair)==2:
                for k,a in pool(planes,area[ids]).items():
                    vec = np.full(len(y),np.nan)
                    vec[ids] = a
                    inner[k][pair] = vec
            elif pair:
                require(np.isnan(z[ids]).all(),'Duplicate prediction')
                z[ids] = planes
            else:
                val = pool(planes,group[1])
        for k,u in pool(z,area).items():
            a,b,diff = apply(arm,k,u,val[k],proof,study,old)
            key = arm+k
            fixed['train'][key],fixed['val'][key] = a,b
            errors['score'] = max(errors['score'],diff)
            if k!=NORMAL[arm]:
                a,b = recalibrate(y,roles,u,inner[k],val[k])
            calibrated['train'][key],calibrated['val'][key] = a,b
        print('Checked per-plane logit replay and nested pooling for',arm,flush=True)
    result = {}
    for s,(_,mass,labels) in data.items():
        groups = stats.draws(labels)
        result[s] = dict(fixed=report(labels,fixed[s]),calibrated=report(labels,calibrated[s]),
                         nonempty=stats.summarize((mass>0).sum(1),groups),
                         share_in_nine=stats.summarize(mass[:,networks.SPARSE].sum(1)/mass.sum(1),groups))
    result['max_replay_error'] = errors
    require(study==seal.verify(root,root/'p2'),'Lock changed while scoring')
    write_json(out/'summary.json',dict(version='WHV-S2',method=digest(Path(__file__)),
               p2=digest(root/'p2/lock.json'),p1=old['lock'],summary=result))
    print('WHV-S2 complete. No model or reference result changed.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
