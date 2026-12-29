"""D2. Reprocess each acquisition independently. No D1 prediction is read here."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import SimpleITK as sitk
import torch

from cortex import anatomy, geometry, inference, networks, quality, readout, scan
from cortex.study import (attribution, dallas_score, freeze, harmony_evaluate, harmony_prepare,
                          intervention_check, quality_fit, reacquisition_fetch as source, weak_verify)
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest

DEPENDENCIES = (anatomy,geometry,inference,networks,quality,readout,scan,attribution,dallas_score,
                freeze,harmony_evaluate,harmony_prepare,intervention_check,quality_fit,source,weak_verify)


def ranks(x):
    _,indices,n = np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(n)-.5*(n-1))[indices]


def positive(x):
    n = (x.size+9)//10
    if n==0 or np.ptp(x)<=1.e-12 or (x>1.e-12).sum()<n:
        return None
    # Descending values with an ascending original position for ties.
    return np.lexsort((np.arange(x.size),-x))[:n]


def confirm(x,y,mask,observed):
    """Independently verify the two statistics on the common aligned footprint."""
    a,b = x[mask],y[mask]
    require(len(a)>0 and np.isfinite(a).all() and np.isfinite(b).all(), 'No common finite values')
    if np.ptp(a)<=1.e-12 or np.ptp(b)<=1.e-12:
        require(observed['rank'] is None,'Unexpected correlation')
    else:
        r,s = ranks(a),ranks(b)
        r -= r.mean()
        s -= s.mean()
        v = (r*s).sum()/math.sqrt((r*r).sum()*(s*s).sum())
        require(observed['rank'] is not None and abs(observed['rank']-v)<1.e-10,
                'Different signed rank agreement')
    u,w = positive(a),positive(b)
    if u is None or w is None:
        require(observed['dice'] is None,'Undefined overlap represented as a number')
    else:
        common = np.intersect1d(u,w,assume_unique=True)
        require(observed['dice']==2*len(common)/(len(u)+len(w)),'Changed top-tenth agreement')
    return dict(common=mask.sum().item(), positive=[int((v>1.e-12).sum()) for v in (a,b)],
                variable=[bool(np.ptp(v)>1.e-12) for v in (a,b)],
                overlap=len(common) if u is not None and w is not None else None)


def maps(first,second):
    if first is None or second is None:
        return dict(state='missing')
    try:
        result = harmony_evaluate.align(first,second)
    except (RuntimeError,ValueError):
        return dict(state='registration')
    if not result['usable']:
        return dict(state=result['reason'],mask=result['mask_dice'])
    x,y = first['signed'],result['signed']
    a,b = first['occ']>.1,result['mask']
    mask = a & b
    sizes = [int(m.sum()) for m in (a,b)]
    require(2*int(mask.sum())/sum(sizes)==result['mask_dice']>=.85,'Misaligned pair')
    outcomes = attribution.agreement(x,y,mask)
    check = confirm(x,y,mask,outcomes)
    return dict(state='aligned',mask=result['mask_dice'],sizes=sizes,**outcomes,**check)


def monitor(path,received,model):
    features = quality_fit.measure(path)
    require(features['pixel']==received['pixel'],'Unexpected quality input')
    if features['values'] is None:
        return dict(available=False,reason=features['reason'])
    values = features['values']
    prob = float(quality.score(values,model)[0])
    terms = [w*max(-5.,min(5.,(values[i]-mu)/sd)) for i,w,mu,sd in
             zip(model['columns'],model['weights'][:-1],model['center'],model['scale'],strict=True)]
    check = 1/(1+math.exp(-model['weights'][-1]-math.fsum(terms)))
    require(abs(check-prob)<1.e-12 and (prob>=model['threshold'])==(check>=model['threshold']),
            'Quality index reconstruction failed')
    return dict(available=True,index=prob,check=check)


def one(path,record,model,aux):
    monitor_result = monitor(path,record,aux)
    if not record['axes']:
        return dict(quality=monitor_result,accepted=False,failure='Ambiguous release axes'),None
    try:
        raw,frame = harmony_prepare.volume(path)
        anatomy_record,prepared = scan.analyze(raw,frame)
    except ValueError as exc:
        return dict(quality=monitor_result,accepted=False,failure=str(exc)[:200]),None
    cover = prepared.coverage
    require(cover['acquired']==record['planes'] and cover['brain']==cover['covered']>0,
            'Incorrect volume coverage')
    x = prepared.features
    grid = prepared.projector.grid
    require(x.shape==(10,64,64,64) and np.allclose(grid[:3,:3],np.eye(3)*grid[0,0]) and
            grid[0,0]>0 and np.isfinite(x).all(),'Different preprocessing')
    item = model.explain(x)
    check,members = intervention_check.direct(
        x,[v.state_dict() for v in model.models],dict(slope=model.slope,offset=model.offset))
    require(check==item.probability and members==item.raw and item.layer==(16,16,16) and
            item.called_ad==(check>=model.threshold),'Different functional reconstruction')
    # The reported volume uses the full mask in the original coordinate system.
    labels = anatomy_record.original_labels
    icv = abs(float(np.linalg.det(frame[:3,:3])))*np.count_nonzero(labels)/1000
    require(abs(icv-x[1].sum(dtype='d')*float(grid[0,0])**3/1000)<1.e-5*icv,
            'Estimated tissue volume not conserved')
    areas = dallas_score.physical(labels,frame)
    fractions = x[2:].sum((1,2,3),dtype='d')/x[1].sum(dtype='d')
    summary = dict(accepted=True,p=item.probability,coverage=cover,parity=item.error,regions=areas,
                   positive=item.display(x[1]>.1,'AD') is not None,
                   fractions=dict(zip(geometry.CHANNELS[2:],fractions.tolist(),strict=True)),
                   readout=readout.explain_readout(model,x,item.probability),
                   icv=icv,quality=monitor_result,logits=item.raw)
    arrays = dict(signal=x[0].copy(),signed=item.signed,occ=x[1].copy(),step=float(grid[0,0]))
    return summary,arrays


def signature(root):
    pilot = freeze.verify_lock(root/'tensors',root/'run')
    aux = quality_fit.verify(root)['models']['full']
    require(pilot['candidate']=='E','Wrong P1 candidate')
    meta = root/source.FOLDER/'inventory.json'
    study = source.verify(root,read(meta))
    model = inference.Ensemble.load(root/'run/frozen/E.pt',pilot['arms']['E']['sha256'])
    state = dict(study='WHV-D2',inputs=digest(meta),plan=digest(source.PLAN),code=digest(Path(__file__)),
                 model=digest(root/'run/lock.json'),monitor=digest(root/'quality/lock.json'),
                 d1=dallas_score.signature(root),registration=sitk.Version_VersionString(),
                 threshold=model.threshold,quality=aux['threshold'],
                 modules={m.__name__:digest(Path(m.__file__)) for m in DEPENDENCIES})
    return study,model,aux,state


def load(path,method,position,record):
    value = read(path)
    require(not path.is_symlink() and value['method']==method and value['pair']==position and
            value['index']==record['index'] and value['files']==[record[k]['digest'] for k in
            ('first','second')] and len(value['scans'])==2,'Paired receipt mismatch')
    return value


def run(root):
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    study,model,aux,state = signature(root)
    folder = root/source.FOLDER/'results'
    private(folder)
    method = folder/'method.json'
    if method.exists():
        require(read(method)==state,'Changed locked study')
    else:
        require(not any(folder.iterdir()),'Unverified previous results')
        write_json(method,state)
    code = digest(method)
    checks = []
    for i,r in enumerate(study):
        path = folder/f'{i:02}.json'
        if not path.exists():
            start = time.monotonic()
            require(not path.is_symlink(),'Unsupported receipt path')
            outputs,fields = [],[]
            for tag,f in zip(('first','second'),source.locations(root,i,r),strict=True):
                output,arrays = one(f,r[tag],model,aux)
                outputs.append(output)
                fields.append(arrays)
            both = maps(*fields)
            write_json(path,dict(method=code,pair=i,index=r['index'],scans=outputs,registration=both,
                                 files=[r[k]['digest'] for k in ('first','second')]))
            print('D2 · paired studies',i+1,'of 10 ·',round(time.monotonic()-start,1),'s',flush=True)
        load(path,code,i,r)
        checks.append(digest(path))
    require(len(checks)==10 and signature(root)[-1]==state,'Changed final state')
    write_json(folder/'finished.json',dict(method=code,receipts=checks))
    print('D2 · all 20 preparations and 10 paired outcomes recorded before review.')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
