"""WHV-P6. Fit and independently replay the training sample, without opening assessment."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.special import expit

from cortex.study import (fit,freeze,motion_augment as aug,motion_head as head,
                          numeric_audit,paired_fit,paired_seal,paired_views,statistics)
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

DIRECTORY='motion-training'
SPLITS=paired_fit.PAIRS+paired_fit.EXTRA


def label(pair):
    require(pair in SPLITS,'Unexpected omissions')
    return 'omit'+''.join(map(str,pair)) if pair else 'final'


def omitted(x,y,folds,pair,arm):
    require(pair in SPLITS and arm in head.ARMS and set(folds)==set(range(4))
            and len(folds)==len(x)==len(y),'Invalid fold assignment')
    active=~np.isin(folds,pair)
    for k in range(4):
        if k not in pair:
            require(set(y[folds==k])=={0,1},'Missing class in retained fold')
    return head.train(x[active],y[active],arm)


def fit_arm(x,y,folds,arm):
    # Each omitted person is excluded also from scaling and every variant loss.
    models={}
    outer=np.full(len(y),np.nan)
    inner={}
    for pair in SPLITS:
        model=omitted(x,y,folds,pair,arm)
        ids=np.isin(folds,pair)
        models[label(pair)]=model
        if pair:
            logits,_=head.predict(model,x[ids,0])
            if len(pair)==1:
                outer[ids]=logits
            else:
                inner[pair]=np.full(len(y),np.nan)
                inner[pair][ids]=logits
    require(len(models)==11 and len(inner)==6 and np.isfinite(outer).all(),'Incomplete fitting')
    nested=paired_seal.nested(y,folds,outer,inner)
    final,_=paired_seal.calibrate(y,outer)
    return dict(fits=models,outer=outer.tolist(),nested=nested,final=final)


def decision(record,fold,x):
    require(fold in (-1,0,1,2,3),'Invalid evaluation role')
    name=label(()) if fold<0 else label((fold,))
    cal=record['final'] if fold<0 else record['nested']['folds'][str(fold)]['calibration']
    raw,parts=head.predict(record['fits'][name],x)
    require(cal['slope']>0 and 0<=cal['threshold']<=1,'Invalid calibration')
    scores=expit(cal['slope']*raw+cal['offset'])
    require(np.isfinite(scores).all(),'Nonfinite score')
    return raw,scores,cal['threshold'],parts


def view_terms(file,row):
    if not row['accepted']:
        require(not file.exists() and row['failure'],'Invalid exclusion')
        return np.full(5,np.nan)
    require(not file.is_symlink() and digest(file)==row['archive'],'Unverified training tensor')
    with np.load(file,allow_pickle=False) as values:
        require(values.files==['x'],'Unexpected variant file')
        return head.terms(values['x'])


def original(root,i,ref):
    with fit.load_array(root/'tensors',i,ref) as data:
        return head.terms(data['x'])


def inputs(root):
    # All assessment arrays and all external acquisitions remain outside this path.
    require(aug.VERSION=='WHV-P6','Incorrect fitting protocol')
    pilot=freeze.verify_lock(root/'tensors',root/'run')
    channels=paired_views.inspect(root,root/'p2','train')
    additional=aug.collect(root)
    lookup={(r['i'],r['view']):r for r in channels+additional}
    require(len(lookup)==128 and len({r['pixel'] for r in channels+additional if 'pixel' in r})
            ==sum('pixel' in r for r in channels+additional),'Repeated training inputs')
    roster=fit.manifest(root/'tensors')
    rows=[]
    y=[]
    for i,r in enumerate(roster):
        if r['split']!='train':
            continue
        parts=[original(root,i,r)]
        for name in head.FITS[1:]:
            parent='p2' if name in paired_views.TRAIN else DIRECTORY
            values=lookup[i,name]
            require(values['source']==r['cache'],'Training linkage changed')
            parts.append(view_terms(root/parent/'train'/f'{name}-{i:03}.npz',values))
        rows.append(parts)
        y.append(r['y'])
    roles=np.array(pilot['folds'])
    require(len(y)==len(roles)==32 and set(roles)=={0,1,2,3} and
            np.all(np.bincount(roles)==8) and sum(y)==21,'Unexpected training assignment')
    return np.stack(rows),np.array(y),roles


def signature(root):
    return dict(version=aug.VERSION,terms=list(head.NAMES),conditions=list(head.FITS),
                plan=digest(aug.PLAN),script=digest(Path(__file__)),numpy=np.__version__,
                scipy=scipy.__version__,python=platform.python_version(),
                upstream=aug.method(root),inputs=digest(root/DIRECTORY/'train/index.json'),
                sources={m.__name__:digest(Path(m.__file__)) for m in
                         (head,freeze,paired_fit,paired_seal,numeric_audit,statistics)})


def fit_all(root):
    spec=signature(root)
    x,y,roles=inputs(root)
    require(x.shape==(32,5,5),'Unexpected training shape')
    models={a:fit_arm(x,y,roles,a) for a in head.ARMS}
    require(signature(root)==spec,'Method changed during fitting')
    return dict(method=spec,models=models,roles=roles.tolist(),
                features=hashlib.sha256(np.ascontiguousarray(x)).hexdigest())


def check(payload):
    require(set(payload['models'])==set(head.ARMS),'Missing comparison')
    folds=np.array(payload['roles'])
    require(len(folds)==32 and set(folds)=={0,1,2,3} and np.all(np.bincount(folds)==8),
            'Unexpected grouping')
    for arm,entry in payload['models'].items():
        require(set(entry['fits'])==set(map(label,SPLITS)),'Missing fitted head')
        for pair in SPLITS:
            m=entry['fits'][label(pair)]
            n=int(np.sum(~np.isin(folds,pair)))
            require(m['n']==n and m['arm']==arm and m['views'][0]==n and
                    np.all(np.asarray(m['coefficients'])>=0) and m['residual']<1e-6 and
                    m['coefficient_error']<1e-6 and m['objective_error']<1e-9,'Training proof failed')
        for k in range(4):
            use=folds==k
            sub=entry['nested']
            c=sub['folds'][str(k)]['calibration']
            p=expit(c['slope']*np.asarray(entry['outer'])[use]+c['offset'])
            require(np.array_equal(p,np.asarray(sub['probability'])[use]) and
                    np.all(np.asarray(sub['thresholds'])[use]==c['threshold']),'Nested values changed')


def verify(root):
    path=root/DIRECTORY/'lock.json'
    locked=read(path)
    receipt=root/(DIRECTORY+'-selection.sha256')
    require(digest(path)==path.with_suffix('.sha256').read_text().strip()==receipt.read_text().strip()
            and locked['method']==signature(root),'Mismatched training receipt')
    check(locked)
    return locked


def run(root,mode):
    require(mode in ('fit','repeat'),'Invalid training mode')
    folder=root/DIRECTORY
    private(folder)
    if mode=='repeat':
        previous=verify(root)
    data=fit_all(root)
    check(data)
    if mode=='fit':
        path=folder/'lock.json'
        proof=path.with_suffix('.sha256')
        if path.exists() or proof.exists():
            require(path.exists() and proof.exists() and digest(path)==proof.read_text().strip() and
                    read(path)==data,'Existing training result differs')
        else:
            write_json(path,data)
            proof.write_text(digest(path)+'\n')
        print('Sealed 33 deterministic fits and their calibrations. No assessment data used.')
        print('P6 lock',digest(path))
    else:
        require(previous==data,'Changed fit or calibration on independent run')
        receipt=folder/'repeated.json'
        note=dict(code=digest(Path(__file__)),lock=digest(folder/'lock.json'),fits=33,identical=True)
        if receipt.exists():
            require(read(receipt)==note,'Reproduction receipt changed')
        else:
            write_json(receipt,note)
        print('All 33 fits, scalings, nested scores, calibrations and thresholds reproduced exactly.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('mode',choices=('fit','repeat'))
    args=cli.parse_args()
    run(args.root,args.mode)
