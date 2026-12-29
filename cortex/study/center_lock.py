"""WHV-L1. Predictions outside the training group and calibration within development."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
import torch

from cortex import inference, networks
from cortex.study import (brainlat_prepare as prep,center_train as train,center_networks as nets,
                          center_sampling as sampling,statistics as stats,numeric_audit as numeric)
from cortex.study.cache import write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


ALL_KINDS=(*nets.ARMS,*sampling.CONTROLS)
CALIBRATE=(3,5,6,7)


def basis(root,out):
    device=read(out/'method.json')['device']
    require(read(out/'method.json')==train.method(root,device),'Wrong development provenance')
    return dict(training=digest(out/'method.json'),complete=digest(out/'complete.json'),
                method=digest(Path(__file__)),inputs=digest(root/prep.INPUT/'index.json'),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (networks,inference,stats,numeric,train,nets,sampling,prep)})


def unchanged(out,records):
    device=read(out/'method.json')['device']
    proof=read(out/'complete.json')
    require(proof['controls']==digest(out/'controls.json') and proof['method']==digest(out/'method.json')
            and len(proof['fits'])==train.N_FITS,'Incomplete fitting record')
    for mask,kind,seed in train.keys():
        key=train.name(mask,kind,seed)
        require(proof['fits'][key]==train.verify_fit(out/key,records,mask,kind,seed,device),
                'Training record changed')
    return proof


def members(out,proof,mask,kind):
    nets_out=[]
    for s in nets.SEEDS:
        k=train.name(mask,kind,s)
        nets_out.append(train.load(out/k,kind,proof['fits'][k]))
    return nets_out


def check_scaling(models,records,mask,kind):
    indices=sampling.partition(records,mask)
    for seed,m in zip(nets.SEEDS,models,strict=True):
        expected=train.setup(kind,records,indices,seed)
        require(m.kind==kind and m.arm==expected.arm,'Model family changed')
        if kind in ('E','V'):
            require(torch.equal(m.centre,expected.centre) and torch.equal(m.spread,expected.spread),
                    'Centering or scaling includes other groups')


def predict(models,array,kind):
    require(len(models)==3 and all(m.kind==kind for m in models),'Bad predictor')
    x=torch.from_numpy(array)[None]
    if kind in ('A','B'):
        x=x[:,:1]
    result=[float(m(x)[0].item()) for m in models]
    require(np.isfinite(result).all(),'Nonfinite omitted-group output')
    return result


@torch.no_grad()
def omitted(root,out,records,proof):
    """One method for all seven fits. Store only excluded people in the score table."""
    control=read(out/'controls.json')
    full={}
    for mask in sampling.SPLITS:
        group={}
        for kind in nets.ARMS:
            models=members(out,proof,mask,kind)
            check_scaling(models,records,mask,kind)
            group[kind]=models
        full[mask]=group
    rows=[]
    fields=[]
    for i,r in enumerate(records):
        center=r['origin']['center']
        key=sampling.group_key(center)
        array=train.tensor(root,r) if r['accepted'] else None
        control_x=sampling.features(r,array)
        fields.append(control_x)
        by_mask={}
        for mask in sampling.SPLITS:
            if key&mask:
                continue
            result={}
            if r['accepted']:
                for kind in nets.ARMS:
                    result[kind]=predict(full[mask][kind],array,kind)
            for kind,values in control_x.items():
                item=control[str(mask)][kind]
                require(item['mask']==mask and item['kind']==kind and i not in item['indices'],
                        'Control model cross-contamination')
                q=float(sampling.logits([values],item['model'])[0])
                require(math.isfinite(q),'Invalid control output')
                result[kind]=[q]
            by_mask[str(mask)]=result
        rows.append(by_mask)
        if (i+1)%20==0:
            print('L1 · out-of-group logits',i+1,'of',len(records),flush=True)
    for mask in sampling.SPLITS:
        for kind in sampling.CONTROLS:
            same=sampling.fit_control(records,fields,mask,kind)
            require(same==control[str(mask)][kind],'Control fit cannot be reconstructed')
    confirm_raw(records,rows)
    return rows


def confirm_raw(records,rows):
    require(len(records)==len(rows),'Omitted predictions missing')
    for i,(r,v) in enumerate(zip(records,rows,strict=True)):
        bit=sampling.group_key(r['origin']['center'])
        require(i==r['i'] and set(v)=={str(m) for m in sampling.SPLITS if not bit&m} and len(v)==3,
                'Unexpected group output')
        for scores in v.values():
            require(set(scores)==(set(ALL_KINDS) if r['accepted'] else {'T_all'}),
                    'Wrong score or missing failure')
            for kind,vec in scores.items():
                require(len(vec)==(3 if kind in nets.ARMS else 1) and np.isfinite(vec).all(),
                        'Invalid score components')


def value(raw):
    """Average in the same precision and order as the production scoring path."""
    if raw is None:
        return np.nan
    if len(raw)==1:
        return float(raw[0])
    require(len(raw)==3,'Expected three seed outputs')
    return float(torch.tensor(raw,dtype=torch.float32).mean().item())


def probability(raw,params):
    if raw is None or params['slope'] is None:
        return np.nan
    a,b=params['slope'],params['offset']
    if len(raw)==1:
        return float(expit(a*value(raw)+b))
    require(len(raw)==3,'Expected three seed outputs')
    return float(networks.score([torch.tensor([v],dtype=torch.float32) for v in raw],a,b).item())


def cutoff(y,p):
    """Keep every eligible denominator, maximize sensitivity after a balanced-accuracy tie."""
    y=stats.labels(y)
    p=np.asarray(p,'d')
    require(y.shape==p.shape and set(y)=={0,1} and not np.isinf(p).any()
            and np.all((p[np.isfinite(p)]>=0)&(p[np.isfinite(p)]<=1)),'Invalid calibration')
    a=p[y==1]
    b=p[y==0]
    eligible=np.unique(p[np.isfinite(p)])
    if len(eligible)<2:
        return None,None
    full=[]
    balanced=[]
    for t in eligible:
        tp=int((a>=t).sum())
        tn=int((b<t).sum())
        if 10*tp>=9*len(a):
            full.append((tn,float(t)))
        balanced.append((tp*len(b)+tn*len(a),tp,float(t)))
    return max(full)[-1] if full else None,max(balanced)[-1]


def calibrate(y,raw):
    y=stats.labels(y)
    z=np.asarray([value(r) for r in raw])
    require(y.shape==z.shape and set(y)=={0,1} and not np.isinf(z).any(),
            'Invalid calibration inputs')
    ok=np.isfinite(z)
    base=dict(n=len(y),available=int(ok.sum()),ad=int(y.sum()),positive_available=int(y[ok].sum()),
              slope=None,offset=None,threshold=None,balanced=None)
    if len(set(y[ok]))<2 or np.ptp(z[ok])<1.e-6:
        return dict(base,failure='insufficient variation or classes')
    try:
        a,b=numeric.fit(z[ok,None],y[ok],np.array([1.,.25]),calibration=True)
    except ValueError:
        return dict(base,failure='calibration failed')
    require(a>=.01 and np.isfinite([a,b]).all(),'Invalid monotone calibration')
    params=dict(base,slope=float(a),offset=float(b),bounded=bool(a<=.0100001))
    p=np.array([probability(v,params) for v in raw])
    require(np.array_equal(ok,np.isfinite(p)),'Lost a raw score')
    h,q=cutoff(y,p)
    return dict(params,threshold=h,balanced=q,failure=None if h is not None else 'infeasible threshold')


def composition(records,mask):
    training=sampling.inner(mask)
    pairs=[]
    for i,record in enumerate(records):
        center=record['origin']['center']
        group=sampling.group_key(center)
        if center in training:
            fit=training[center]
            require((fit|group)==mask and not (fit&group) and fit in sampling.SPLITS,
                    'Calibration observes a forbidden center')
            pairs.append([i,fit])
    require(len(pairs)==len(set(i for i,_ in pairs))>0,'Incorrect calibration denominator')
    return pairs


def calibration(records,raw,mask):
    pairs=composition(records,mask)
    entries={}
    for kind in ALL_KINDS:
        y=[records[i]['origin']['y'] for i,m in pairs]
        logits=[raw[i][str(m)].get(kind) for i,m in pairs]
        entries[kind]=calibrate(y,logits)
    return dict(mask=mask,source=pairs,models=entries)


def compute(records,raw):
    confirm_raw(records,raw)
    return {str(mask):calibration(records,raw,mask) for mask in CALIBRATE}


def seal(root,out):
    torch.set_num_threads(2)
    rows=prep.validate(root,verify=False)
    method=basis(root,out)
    start=time.monotonic()
    proof=unchanged(out,rows)
    scores=omitted(root,out,rows,proof)
    cuts=compute(rows,scores)
    require(basis(root,out)==method,'Analysis inputs changed')
    path=out/'omitted.json'
    if not path.exists():
        write_json(path,scores)
    require(read(path)==scores,'Omitted predictions changed under CPU replay')
    obj={'method':method,'calibrations':cuts,'outputs':digest(path)}
    dest=out/'lock.json'
    if not dest.exists():
        write_json(dest,obj)
    require(obj==read(dest),'Earlier decision rules disagree')
    stamp=out/'lock.sha256'
    if not stamp.exists():
        stamp.write_text(digest(dest)+'\n')
    require(stamp.read_text().strip()==digest(dest),'Receipt disagrees')
    print('L1 group calibrations sealed. Elapsed',round(time.monotonic()-start,1),'s')


def verify(root,out):
    require(out.name in (train.FOLDER,train.FOLDER+'-repeat') and out.parent==root
            and not out.is_symlink(),'Unrecognized location')
    key=digest(out/'lock.json')
    require(key==(out/'lock.sha256').read_text().strip()==
            (root/(out.name+'-selection.sha256')).read_text().strip(),'No independent receipt')
    lock=read(out/'lock.json')
    require(lock['method']==basis(root,out) and lock['outputs']==digest(out/'omitted.json'),
            'Version or score change')
    raw=read(out/'omitted.json')
    rows=prep.validate(root,verify=False)
    proof=unchanged(out,rows)
    require(compute(rows,raw)==lock['calibrations'],'Calibration changed')
    return lock,proof,rows,raw


def compare(root):
    torch.set_num_threads(2)
    main=root/train.FOLDER
    twin=root/(train.FOLDER+'-repeat')
    a,proof_a,rows,scores=verify(root,main)
    b,proof_b,other,values=verify(root,twin)
    require(rows==other and a['method']['training']==b['method']['training'] and
            proof_a['controls']==proof_b['controls'],'Different inputs or control fits')
    identical=logs=epochs=0
    maximum=0.
    for m,kind,s in train.keys():
        key=train.name(m,kind,s)
        doc=key+'.json'
        path=key+'.pt'
        left=read(main/doc)
        right=read(twin/doc)
        require(not (main/path).samefile(twin/path) and not (main/doc).samefile(twin/doc),
                'These are the same training files')
        identical+=int(proof_a['fits'][key]['weights']==proof_b['fits'][key]['weights'])
        logs+=int(left['history']==right['history'])
        epochs+=sum(l==r for l,r in zip(left['history'],right['history'],strict=True))
        first=train.load(main/key,kind,proof_a['fits'][key]).state_dict()
        second=train.load(twin/key,kind,proof_b['fits'][key]).state_dict()
        maximum=max(maximum,max(float((first[k]-second[k]).abs().max()) for k in first))
    require(not (main/'controls.json').samefile(twin/'controls.json') and
            not (main/'omitted.json').samefile(twin/'omitted.json'),'Repeated file identity')
    record=dict(n=train.N_FITS,identical=identical,history=logs,epochs=epochs,
                maximum=maximum,controls=len(sampling.SPLITS)*len(sampling.CONTROLS),
                scores_equal=scores==values,calibrations_equal=a['calibrations']==b['calibrations'],
                locks=[digest(path/'lock.json') for path in (main,twin)])
    write_json(main/'repeated.json',record)
    print('Repeated group fits compared',record)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('action',choices=('seal','repeat','compare'))
    args=cli.parse_args()
    if args.action=='compare':
        compare(args.root)
    else:
        seal(args.root,args.root/(train.FOLDER+('-repeat' if args.action=='repeat' else '')))
