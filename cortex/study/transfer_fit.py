"""Thirty-three deterministic WHV-T1 heads. Training-only features and nested calibration."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit
from cortex.study import fit,numeric_audit as numeric,paired_seal as seal,paired_fit
from cortex.study import transfer_encoder as enc,transfer_cache as cache
from cortex.study.cache import private,write_json
from cortex.study.prepare import digest,require
from cortex.study.overlap import read

ARMS = ('K','K0','L')
SPLITS = paired_fit.omissions('F')


def cube(fields,arm):
    require(arm in ARMS,'Unknown transfer model')
    v = fields['K0' if arm=='K0' else 'K']
    require(v.shape==(64,*enc.FINAL) and np.isfinite(v).all(),'Missing frozen activation')
    if arm=='L':
        t = fields['tissues']
        require(t.shape==(8,*enc.FINAL) and np.isfinite(t).all(),'Missing tissue volume')
        v = np.concatenate([v,t],axis=0)
    return v.astype('d')


def descriptor(fields,arm):
    return cube(fields,arm).mean((1,2,3))


def estimate(arm,x,y):
    """Only eligible training features and labels enter standardization and the objective."""
    n,d = x.shape
    require(arm in ARMS and d==(72 if arm=='L' else 64) and y.shape==(n,) and
            set(y)=={0,1} and np.isfinite(x).all(),'Invalid training features')
    mean,s = x.mean(0),x.std(0)
    s[s<1e-8] = 1.
    z = (x-mean)/s
    prior = np.r_[np.full(64,64.),np.full(8,8.)] if arm=='L' else np.full(64,32.)
    parameters = numeric.fit(z,y,np.r_[prior,.01])
    require(np.isfinite(parameters).all() and parameters.shape==(d+1,),'Failed linear head')
    return dict(arm=arm,n=n,center=mean.tolist(),scale=s.tolist(),weight=parameters[:-1].tolist(),
                offset=float(parameters[-1]))


def raw_logits(head,x):
    require(x.ndim==2 and x.shape[1]==len(head['center']) and np.isfinite(x).all(),'Bad descriptors')
    z = (x-np.asarray(head['center']))/np.asarray(head['scale'])
    a = np.einsum('ij,j->i',z,np.array(head['weight']),optimize=False)+head['offset']
    require(np.isfinite(a).all(),'Nonfinite logit')
    return a


def output(head,cal,v):
    a = float(raw_logits(head,v[None])[0])
    return a,float(expit(a*cal['slope']+cal['offset']))


def key(omit):
    return ''.join(str(i) for i in omit) if omit else 'full'


def train(arm,x,y,roles):
    require(x.ndim==2 and len(x)==32 and roles.shape==y.shape==(32,) and
            set(roles)==set(range(4)) and all(sum(roles==i)==8 for i in range(4)),
            'Unexpected outer development folds')
    outer = np.full(32,np.nan)
    inner = {p:np.full(32,np.nan) for p in paired_fit.PAIRS}
    records = {}
    for omit in SPLITS:
        use = ~np.isin(roles,omit)
        head = estimate(arm,x[use],y[use])
        require(head['n']==32-len(omit)*8,'Leakage in head training')
        held = np.flatnonzero(~use)
        if len(held):
            target = inner[omit] if len(omit)==2 else outer
            require(np.isnan(target[held]).all(),'Duplicate held-out scores')
            target[held] = raw_logits(head,x[held])
        records[key(omit)] = dict(omitted=list(omit),training=np.flatnonzero(use).tolist(),head=head)
    require(len(records)==11 and np.isfinite(outer).all(),'Transfer fits incomplete')
    nested = seal.nested(y,roles,outer,inner)
    final,probs = seal.calibrate(y,outer)
    return dict(fits=records,nested=nested,final=final,outer=outer.tolist(),oof=probs.tolist())


def select(lock,arm,role):
    require(arm in ARMS and role in (-1,0,1,2,3),'Invalid transfer assignment')
    study = lock['models'][arm]
    omitted = [] if role<0 else [role]
    v = study['fits'][key(omitted)]
    require(v['omitted']==omitted and v['head']['arm']==arm,'Wrong trained head')
    calibration = study['final'] if role<0 else study['nested']['folds'][str(role)]['calibration']
    return v['head'],calibration


def method(root):
    from cortex.study import transfer_eval,transfer_challenge,transfer_report,paired_stats,attribution
    from cortex.study import norm_stats,norm_score,norm_audit,paired_views,paired_report,harmony_prepare
    from cortex import scan,anatomy
    modules = (fit,numeric,seal,paired_fit,enc,cache,transfer_eval,transfer_challenge,transfer_report,
               paired_stats,attribution,norm_stats,norm_score,norm_audit,paired_views,paired_report,
               harmony_prepare,scan,anatomy)
    return dict(version='WHV-T1',training=digest(Path(__file__)),
                sources={m.__name__:digest(Path(m.__file__)) for m in modules},
                features=digest(root/'transfer/train/index.json'),
                preparation=cache.signature(root,'train'))


def verify(root,receipt=True):
    path = root/'transfer/lock.json'
    require(digest(path)==path.with_suffix('.sha256').read_text().strip(),'Unverified transfer lock')
    if receipt:
        require(digest(path)==(root/'transfer-selection.sha256').read_text().strip(),
                'Unverified transfer receipt')
    data = read(path)
    require(data['method']==method(root) and set(data['models'])==set(ARMS),'Incompatible transfer lock')
    prior = read(root/'p2/lock.json')
    require(prior['roles']==data['roles'],'Fold mismatch')
    roles = np.array(data['roles'])
    for name,m in data['models'].items():
        require(set(m['fits'])=={key(p) for p in SPLITS},'Incomplete head set')
        for omit in SPLITS:
            r = m['fits'][key(omit)]
            require(r['omitted']==list(omit) and r['head']['arm']==name and
                    r['training']==np.flatnonzero(~np.isin(roles,omit)).tolist() and
                    r['head']['n']==len(r['training']),'Wrong head membership')
    return data


def build(root):
    out = root/'transfer'
    private(out)
    require(not (out/'lock.json').exists(),'Transfer study already locked')
    entries = cache.inspect(root,'train')
    m = method(root)
    roster = fit.manifest(root/'tensors')
    y = np.array([roster[v['i']]['y'] for v in entries])
    roles = fit.split_folds(y)
    require(all(roster[r['i']]['split']=='train' for r in entries) and
            read(root/'p2/lock.json')['roles']==roles.tolist(),'Wrong training roles')
    features = {a:[] for a in ARMS}
    for r in entries:
        data = cache.load(root,'train',r)
        for a in ARMS:
            features[a].append(descriptor(data,a))
    models = {a:train(a,np.stack(features[a]),y,roles) for a in ARMS}
    require(method(root)==m and cache.inspect(root,'train')==entries,'Inputs changed')
    result = dict(method=m,roles=roles.tolist(),models=models)
    write_json(out/'lock.json',result)
    proof = digest(out/'lock.json')
    (out/'lock.sha256').write_text(proof+'\n')
    require(verify(root,False)==result,'Invalid transfer serialization')
    print('33 transfer fits and their thresholds locked. No validation or external records.')
    print('Transfer manifest SHA-256',proof)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    build(cli.parse_args().root)
