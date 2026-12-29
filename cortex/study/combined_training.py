"""WHV-L7. Train, verify and seal the combined models before group assessment."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import os
import numpy as np
import scipy
import torch

from cortex.study import (combined_fit as fit, center_report as parent, center_sampling as groups,
    center_lock as base, center_capture, local_training as local, local_report as previous,
    uncertainty_report as checks)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import require,digest

PLAN=Path(__file__).resolve().parents[2]/'docs/whole-volume/combined-model.md'
FOLDER='combined-training'
CENTERS=checks.CENTERS
RUNS=('initial','repetition')


def signature(root):
    primary,_,_=checks.inputs(root)
    files=('local-training/lock.json','local-training/repeated.json',
           'local-training/results/clinical.json','local-training/results/maps.json')
    require(all((root/p).is_file() and not (root/p).is_symlink() for p in files),
            'Missing profile analysis or unexpected link')
    return dict(method='WHV-L7',parent=primary,
        local={v:digest(root/v) for v in files},plan=digest(PLAN),code=digest(Path(__file__)),
        modules={m.__name__:digest(Path(m.__file__)) for m in
             (fit,base,parent,groups,local,previous,checks)},numpy=np.__version__,scipy=scipy.__version__,
        torch=str(torch.__version__))


def verified(root):
    require(root.is_dir() and not root.is_symlink(),'Unrecognized study root')
    method=signature(root)
    _,comp,clinical=checks.inputs(root)
    a,b=[base.verify(root,root/(parent.train.FOLDER+suffix)) for suffix in ('','-repeat')]
    rows,raw,repeat=checks.verify_pair(comp,a,b)
    expected=Counter({(k,y):checks.COUNTS[k][y] for k in CENTERS for y in (0,1)})
    require(parent.flow(rows)==clinical['flow'] and len(rows)==281 and
            Counter((r['origin']['center'],r['origin']['y']) for r in rows)==expected,
            'Mismatched L1 cohorts')
    for original in (raw,repeat):
        checks.roster(rows,original)
    profile=local.check(root)
    report=read(root/local.FOLDER/'results/clinical.json')
    require(report['method']==previous.version(root) and
            report['evidence']==method['local']['local-training/results/maps.json'],
            'Different local-study report')
    features=[np.array(x,dtype=float) if x is not None else None for x in profile['profiles']]
    require(profile['raw']==local.omitted(rows,features,profile['models']) and
            profile['calibrations']==local.calibrate(rows,profile['raw']),'Profiles do not reproduce')
    require(method==signature(root),'Study changed during verification')
    return method,rows,dict(initial=(a[0],raw),repetition=(b[0],repeat)),profile


def vector(raw,profiles,i,mask,accepted):
    """Handle one permitted input. Never look at a different group to fill a failure."""
    key=str(mask)
    require(key in raw[i] and key in profiles[i],'Wrong group or missing input')
    a,b=raw[i][key],profiles[i][key]
    if not accepted:
        require(set(a)=={'T_all'} and not b,'Unexpected score for a rejected record')
        return None
    result=[]
    for k in fit.MEMBERS:
        vals=(b if k=='Pair' else a).get(k)
        require(type(vals) is list and len(vals)==(1 if k in ('J','Pair') else 3)
                and np.isfinite(vals).all(),'Missing or invalid ensemble input')
        result.append(base.value(vals))
    require(np.isfinite(result).all(),'Invalid averaged logit')
    return result


def training(rows,raw,profiles,mask):
    require(len(rows)==len(raw)==len(profiles) and mask in base.CALIBRATE,'Incorrect training data')
    picked=base.composition(rows,mask)
    available=[]
    y=[]
    site=[]
    x=[]
    for j,(i,m) in enumerate(picked):
        row=rows[i]
        origin=row['origin']
        group=groups.group_key(origin['center'])
        require(mask&group and m==mask^group and group&m==0 and
                row['i']==i and type(row['accepted']) is bool and origin['y'] in (0,1),
                'Invalid training membership')
        y.append(origin['y'])
        z=vector(raw,profiles,i,m,row['accepted'])
        if z is not None:
            available.append(j)
            site.append(group)
            x.append(z)
    require(set(site)=={groups.group_key(k) for k in groups.groups(mask)},
            'A training center has no accepted cases')
    return np.asarray(x),np.asarray(y),np.asarray(site),np.array(available),picked


def combine(rows,raw,profiles,mask):
    """Use only groups named by mask. No assessment occurs in this function."""
    x,y,group,which,source=training(rows,raw,profiles,mask)
    result={}
    for name in fit.RULES:
        model=fit.fit(x,y[which],group,name)
        values,_=fit.predict(model,x)
        represented=[None]*len(y)
        for j,value in zip(which,values,strict=True):
            represented[j]=[float(value)]
        result[name]=dict(fit=model,calibration=base.calibrate(y,represented))
    cells=[dict(group=k,label=v,planned=sum(rows[i]['origin']['center']==k and
             rows[i]['origin']['y']==v for i,m in source),
             accepted=int(np.count_nonzero((group==groups.group_key(k))&(y[which]==v))))
           for k in groups.groups(mask) for v in (0,1)]
    require(sum(r['accepted'] for r in cells)==len(x) and
            sum(r['planned'] for r in cells)==len(y),'Incomplete cell accounting')
    return dict(mask=mask,source=source,cells=cells,models=result)


def fit_all(rows,run,profiles):
    original,raw=run
    require(base.compute(rows,raw)==original['calibrations'],'Parent calibration changed')
    return {str(mask):combine(rows,raw,profiles,mask) for mask in base.CALIBRATE}


def locked(root):
    method,rows,runs,profile=verified(root)
    results={name:fit_all(rows,runs[name],profile['raw']) for name in RUNS}
    if runs['initial'][1]==runs['repetition'][1]:
        require(results['initial']==results['repetition'],'An identical repetition changed')
    require(method==signature(root),'Changed earlier analysis')
    return dict(method=method,training=results),rows,runs,profile


def confirm(root):
    folder=root/FOLDER
    files=[folder/'lock.json',folder/'lock.sha256',root/(FOLDER+'-selection.sha256')]
    require(not folder.is_symlink() and all(p.is_file() and not p.is_symlink() for p in files),
            'Missing protected fit or independent receipt')
    sha=digest(files[0])
    require(all(p.read_text().strip()==sha for p in files[1:]),'Combination lock mismatch')
    doc,rows,runs,profile=locked(root)
    require(read(files[0])==doc,'Recomputed ensemble differs')
    return doc,rows,runs,profile


def train(root):
    torch.set_num_threads(2)
    doc,_,__,___=locked(root)
    path=root/FOLDER
    require(not path.is_symlink(),'Unexpected training location')
    private(path)
    target=path/'lock.json'
    require(not target.is_symlink(),'Unexpected fit destination')
    center_capture.store(target,doc)
    h=digest(target)
    pin=path/'lock.sha256'
    require(not pin.is_symlink(),'Unexpected digest destination')
    if not pin.exists():
        with pin.open('x') as f:
            f.write(h+'\n')
    require(pin.read_text().strip()==h,'Saved digest differs')
    print('L7 sealed 4 masks and 3 rules on each of two training repetitions.',h)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    os.umask(0o077)
    train(parser.parse_args().root)
