"""Seal nested cutoffs and post hoc robustness training before assessment.

Only original training data and clean training out-of-fold logits enter here.
Explicit-sum optimizers match the audit of the original calibration recipe.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit

from cortex import inference, networks
from cortex.study import fit,freeze,numeric_audit as numeric,paired_fit as study
from cortex.study import paired_views as views,statistics as stats
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest


def calibrate(y,logits):
    y = stats.labels(y)
    v = np.asarray(logits,dtype='d')
    require(v.shape==y.shape and np.isfinite(v).all() and np.ptp(v)>=1e-6,'Flat calibration scores')
    a,b = numeric.fit(v,y,np.array([1.,.25]),calibration=True)
    p = expit(a*v+b)
    threshold = stats.operating_point(y,p)
    return dict(slope=float(a),offset=float(b),threshold=threshold,floor_bound=bool(a<=.0100001)),p


def simple(x,y,use):
    require(set(y[use])=={0,1},'Missing class')
    center = x[use].mean(0)
    scale = x[use].std(0)
    scale[scale<1e-8]=1.
    z = (x-center)/scale
    penalty = np.r_[np.full(x.shape[1],max(2.,x.shape[1]*.5)),.01]
    w = numeric.fit(z[use],y[use],penalty)
    return np.einsum('ij,j->i',z,w[:-1],optimize=False)+w[-1]


def reference(file,fold,seed,arm,roles,proof):
    """Verify all original outer split assignments and checkpoint bytes."""
    base = f'fold{fold}_{seed}'
    entry = file/(base+'.json')
    require(digest(entry)==proof['records'][base],'P1 fit record changed')
    record = read(entry)
    study.valid({**record,'omitted':[fold]},(fold,),seed,arm,roles,file/(base+'.pt'),record['device'])
    return record


def results(root,out,arm,roles,proof):
    folder = out/arm
    details = read(folder/'method.json')
    device = details['device']
    require(details==study.signature(root,out,arm,device),'Different training methods')
    files = {}
    outer = np.full((len(roles),3),np.nan)
    inner = {pair:np.full_like(outer,np.nan) for pair in study.PAIRS}
    for j,seed in enumerate(networks.SEEDS):
        for pair in study.omissions(arm):
            key = study.name(pair,seed)
            path = folder/(key+'.json')
            entry = read(path)
            study.valid(entry,pair,seed,arm,roles,folder/(key+'.pt'),device)
            files[key] = dict(record=digest(path),weights=entry['model_hash'])
            if len(pair)==2:
                inner[pair][entry['excluded_ids'],j] = entry['excluded_logits']
            elif len(pair)==1:
                outer[entry['excluded_ids'],j] = entry['excluded_logits']
        if arm!='F':
            for k in range(4):
                record = reference(root/'run'/arm,k,seed,arm,roles,proof['arms'][arm])
                outer[record['excluded_ids'],j] = record['excluded_logits']
    require(np.isfinite(outer).all(),'Missing outer scores')
    if arm!='F':
        np.testing.assert_array_equal(outer,proof['arms'][arm]['oof_logits'])
    return outer.mean(1),{pair:a.mean(1) for pair,a in inner.items()},files


def nested(y,roles,outer,pairs):
    require(len(y)==len(roles)==len(outer) and set(roles)=={0,1,2,3} and
            np.isfinite(outer).all(),'Incomplete split')
    p = np.full(len(y),np.nan)
    t = p.copy()
    splits = {}
    for k in range(4):
        use = roles!=k
        oof = np.full(len(y),np.nan)
        for j in range(4):
            if j==k:
                continue
            pair = tuple(sorted((j,k)))
            v = pairs[pair]
            require(np.array_equal(np.isfinite(v),np.isin(roles,pair)),'Inner omission mismatch')
            oof[roles==j] = v[roles==j]
        require(np.array_equal(np.isfinite(oof),use),'Leakage in nested calibration')
        cal,prob = calibrate(y[use],oof[use])
        train = (prob>=cal['threshold'])==y[use]
        accuracy = float(np.mean([train[y[use]==g].mean() for g in (0,1)]))
        splits[str(k)] = dict(calibration=cal,balanced_accuracy=accuracy,
                              brier=float(np.mean((prob-y[use])**2)),n=int(use.sum()))
        p[~use] = expit(cal['slope']*outer[~use]+cal['offset'])
        t[~use] = cal['threshold']
    require(np.isfinite(p).all() and np.isfinite(t).all(),'Missing outer decision')
    return dict(probability=p.tolist(),thresholds=t.tolist(),folds=splits)


def nested_control(y,roles,x):
    logits = np.full(len(y),np.nan)
    for k in range(4):
        use = roles!=k
        logits[~use] = simple(x,y,use)[~use]
    pairs = {}
    for pair in study.PAIRS:
        use = ~np.isin(roles,pair)
        pairs[pair] = np.where(use,np.nan,simple(x,y,use))
    return nested(y,roles,logits,pairs)


def selection(models,roles):
    chosen = []
    for k in range(4):
        inner = {arm:models[arm]['folds'][str(k)] for arm in ('D','E')}
        chosen.append(max(inner,key=lambda a:(inner[a]['balanced_accuracy'],-inner[a]['brier'],int(a=='D'))))
    return dict(chosen=chosen,**{key:[models[chosen[f]][key][i] for i,f in enumerate(roles)]
                                  for key in ('probability','thresholds')})


def signature(root,out):
    from cortex.study import paired_report, paired_stats
    modules = (study,views,numeric,stats,fit,freeze,networks,inference,paired_report,paired_stats)
    return dict(version=views.VERSION,method=digest(Path(__file__)),
                sources={m.__name__:digest(Path(m.__file__)) for m in modules},
                pilot=digest(root/'run/lock.json'),data=digest(root/'tensors/index.json'),
                augmentations=digest(out/'train/index.json'))


def verify(root,out):
    proof = freeze.verify_lock(root/'tensors',root/'run')
    lock = read(out/'lock.json')
    require(digest(out/'lock.json')==(out/'lock.sha256').read_text().strip(),'Broken paired-fit seal')
    require(lock['method']==signature(root,out) and lock['roles']==proof['folds'],'Changed method')
    for arm,files in lock['fits'].items():
        require(len(files)==3*len(study.omissions(arm)),'Missing training data')
        for base,hashes in files.items():
            require(Path(base).name==base and digest(out/arm/(base+'.json'))==hashes['record'] and
                    digest(out/arm/(base+'.pt'))==hashes['weights'],'Different fit or weights')
    return lock


def seal(root,out):
    private(out)
    require(not (out/'lock.json').exists(),'Already locked')
    proof = freeze.verify_lock(root/'tensors',root/'run')
    train = views.inspect(root,out,'train')
    method = signature(root,out)
    rows = fit.manifest(root/'tensors')
    y = np.asarray([r['y'] for r in rows if r['split']=='train'])
    roles = fit.split_folds(y)
    require(proof['folds']==roles.tolist() and len(roles)==32,'Changed split')
    models,files = {},{}
    for arm in study.ARMS:
        o,pair,files[arm] = results(root,out,arm,roles,proof)
        models[arm] = nested(y,roles,o,pair)
        if arm=='F':
            final,probs = calibrate(y,o)
            models[arm].update(refit=final,oof=probs.tolist())
    models['choose_DE'] = selection(models,roles)
    for k,x in freeze.features(root/'tensors',rows,'train').items():
        models[k] = nested_control(y,roles,x)
    n = sum(len(v) for v in files.values())
    require(n==141 and method==signature(root,out),'Incomplete experiment')
    write_json(out/'lock.json',dict(method=method,roles=roles.tolist(),models=models,fits=files,
               training_views=len(train),training_failures=sum(not r['accepted'] for r in train)))
    (out/'lock.sha256').write_text(digest(out/'lock.json')+'\n')
    verify(root,out)
    print(f'Frozen {n} new fits and {len(models)} nested analyses. Assessment data were not read.')
    print('Locked manifest SHA-256',digest(out/'lock.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    seal(args.root,args.out)
