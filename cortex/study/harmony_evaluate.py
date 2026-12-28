"""WHV-R1 · Scanner and repeat-session variation among ON-Harmony volunteers.

No diagnostic labels are read, inferred or used as a performance reference.
All acquisition and participant records must remain in protected local storage.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import csv
import json
from pathlib import Path
import time
import numpy as np
import SimpleITK as sitk
import torch

from cortex import anatomy,geometry,scan
from cortex.inference import Ensemble
from cortex.study import attribution as xi, harmony_prepare
from cortex.study.cache import private, write_json
from cortex.study.freeze import verify_lock
from cortex.study.prepare import require,digest

MIN_DICE=.85


def image(a,step):
    result=sitk.GetImageFromArray(np.ascontiguousarray(a,dtype='f'))
    spacing=[float(step)]*3
    result.SetSpacing(spacing)
    result.SetOrigin([-.5*(size-1)*s for size,s in zip(result.GetSize(),spacing)])
    return result


def registration(fixed,moving):
    """Fit only to T1 signal on centered grids. Transform is reference to moving."""
    tx=sitk.Euler3DTransform()
    tx.SetCenter((0.,0.,0.))
    method=sitk.ImageRegistrationMethod()
    method.SetNumberOfThreads(1)
    method.SetInitialTransform(tx,inPlace=True)
    method.SetMetricAsCorrelation()
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=1.5,minStep=.015,
                                                   numberOfIterations=85,relaxationFactor=.65,
                                                   gradientMagnitudeTolerance=1e-7)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([2,1])
    method.SetSmoothingSigmasPerLevel([2.,0.])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.Execute(fixed,moving)
    if not np.isfinite(tx.GetParameters()).all():
        raise ValueError('Nonfinite registration')
    return tx


def pull(source,frame,tx):
    return sitk.GetArrayFromImage(sitk.Resample(source,frame,tx,sitk.sitkLinear,0.,sitk.sitkFloat32))


def align(base,moving):
    fixed=image(base['signal'],base['step'])
    sample=image(moving['signal'],moving['step'])
    tx=registration(fixed,sample)
    support=pull(image(moving['occ'],moving['step']),fixed,tx)>.1
    dc=xi.dice(base['occ']>.1,support)
    if dc is None or dc<MIN_DICE:
        return dict(mask_dice=dc,usable=False,reason='overlap')
    field=pull(image(moving['signed'],moving['step']),fixed,tx)
    if not np.isfinite(field).all():
        return dict(mask_dice=dc,usable=False,reason='nonfinite')
    return dict(mask_dice=dc,usable=True,signed=field,mask=support,
                transform=list(tx.GetParameters()))


def groups(rows):
    primary=defaultdict(list)
    repeats=defaultdict(list)
    for i,r in enumerate(rows):
        k=r['participant']
        if r['run']==1:
            primary[k].append(i)
        repeats[(k,r['scanner'])].append(i)
    same={}
    for (k,scanner),ids in repeats.items():
        if len(ids)==1:
            continue
        require(k not in same and sorted(rows[i]['run'] for i in ids)==list(range(1,7)),
                'Ambiguous repeat-session sequence')
        same[k]=sorted(ids,key=lambda i:rows[i]['run'])
    return dict(primary),same


def describe(ids,rows,threshold):
    valid=[i for i in ids if rows[i]['accepted']]
    p=np.array([rows[i]['p'] for i in valid])
    r=dict(available=len(valid),total=len(ids),pairs=len(valid)*(len(valid)-1)//2,
           complete=len(valid)==len(ids),mad=None,span=None,flip=None,sd=None,
           median=xi.median(p),margin=xi.median(np.abs(p-threshold)))
    if len(p)>1:
        r.update(mad=xi.median([abs(a-b) for a,b in combinations(p,2)]),
                 span=float(np.ptp(p)),flip=bool(np.any(p>=threshold) and np.any(p<threshold)),
                 sd=float(p.std(ddof=1)))
    return r


def maps(ids,rows,arrays):
    aligned=[]
    record=[]
    base=None
    for i in ids:
        if not rows[i]['accepted']:
            continue
        scan=arrays[i]
        if base is None:
            base=scan
            info=dict(mask_dice=1.,usable=True,signed=base['signed'],mask=base['occ']>.1)
        else:
            try:
                info=align(base,scan)
            except (RuntimeError,ValueError):
                info=dict(mask_dice=None,usable=False,reason='registration')
        if info['usable']:
            signal,mask=info.pop('signed'),info.pop('mask')
            aligned.append((signal,mask))
        record.append(dict(i=i,**info))
    paired=[xi.agreement(a,b,ma&mb) for (a,ma),(b,mb) in combinations(aligned,2)]
    return dict(registrations=record,aligned=len(aligned),pairs_aligned=len(paired),
                pairs_rank=sum(p['rank'] is not None for p in paired),
                pairs_dice=sum(p['dice'] is not None for p in paired),
                median_registration=xi.median([q['mask_dice'] for q in record[1:]]),
                rank=xi.median([p['rank'] for p in paired]),
                dice=xi.median([p['dice'] for p in paired]))


def aggregate(records):
    items=list(records.values())
    fields=('mad','span','sd','flip','median','margin','rank','dice','median_registration')
    r={k:xi.summary([v[k] for v in items]) for k in fields}
    for k in ('total','available','pairs','complete','aligned','pairs_aligned','pairs_rank','pairs_dice'):
        r[k]=int(sum(v[k] for v in items))
    r['people']=len(items)
    r['possible_pairs']=sum(v['total']*(v['total']-1)//2 for v in items)
    r['switches']=sum(v['flip'] is True for v in items)
    r['registration_failures']=r['available']-r['aligned']
    r['registration_attempts']=r['available']-sum(v['available']>0 for v in items)
    return r


def compare(across,within):
    deltas={}
    for k in ('mad','span','sd','flip','rank','dice'):
        paired=[(across[p][k],within[p][k]) for p in within
                if across[p][k] is not None and within[p][k] is not None]
        deltas[k]=dict(across=xi.summary([a for a,b in paired]),within=xi.summary([b for a,b in paired]),
                       difference=xi.summary([float(a)-float(b) for a,b in paired]))
    return deltas


def devices(rows):
    grouped=defaultdict(list)
    for r in rows:
        if r['run']==1:
            grouped[r['scanner']].append(r)
    return {scanner:dict(n=len(vals),score=xi.summary([r.get('p') for r in vals]))
            for scanner,vals in grouped.items()}


def evaluate(tensors,run,source,prepared,out):
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    private(out)
    lock=verify_lock(tensors,run)
    arm=lock['candidate']
    net=Ensemble.load(run/'frozen'/f'{arm}.pt',lock['arms'][arm]['sha256'])
    scans=harmony_prepare.audit(source)
    data=json.loads((prepared/'index.json').read_text())
    rows=data['scans']
    require(data['method']==dict(release=digest(source/'inventory.json'),geometry=digest(Path(geometry.__file__)),
            scan=digest(Path(scan.__file__)),atlas=anatomy.MODEL_DIGEST,
            segmentation=digest(Path(anatomy.__file__)),prepare=digest(Path(harmony_prepare.__file__))),
            'Preprocessing changed')
    require(len(scans)==len(rows)==165 and all(all(r[k]==v for k,v in item.items())
            for item,r in zip(scans,rows)),'Changed acquisition roster')
    across,within=groups(rows)
    require(len(across)==20 and len(within)==9,'Wrong repeat groups')
    with (source/'participants.tsv').open() as f:
        demographics=list(csv.DictReader(f,delimiter='\t'))
    require(len(demographics)==20 and set(across)=={d['participant_id'] for d in demographics},
            'Demographic linkage error')
    age=[int(float(r['age'])) for r in demographics]
    summary=dict(people=len(age),age_bounds=[min(age),max(age)],sex=dict(Counter(r['sex'] for r in demographics)),
                 phase=dict(Counter(r['phase'] for r in demographics)))
    signature=dict(method=digest(Path(__file__)),metrics=digest(Path(xi.__file__)),
                   selection=digest(run/'lock.json'),arm=arm,cohort=digest(prepared/'index.json'),
                   sitk=sitk.Version_VersionString())
    status=out/'method.json'
    if status.exists():
        require(signature==json.loads(status.read_text()),'Methods changed. Use a fresh directory')
    else:
        write_json(status,signature)
    groups_out={'cross':{},'same':{}}
    for n,(person,first) in enumerate(across.items(),1):
        begin=time.monotonic()
        keys=dict(cross=first)
        if person in within:
            keys['same']=within[person]
        ids=sorted(set(i for series in keys.values() for i in series))
        arrays={}
        for i in ids:
            r=rows[i]
            if not r['accepted']:
                continue
            path=prepared/f'{i:03}.npz'
            require(digest(path)==r['hash'],'Technical tensor changed')
            with np.load(path,allow_pickle=False) as ar:
                x,grid=ar['x'],ar['grid']
            require(x.shape==(10,64,64,64) and np.allclose(grid[:3,:3],np.eye(3)*grid[0,0])
                    and grid[0,0]>0,'Unsupported repeat geometry')
            item=net.explain(x if arm=='E' else x[:1])
            arrays[i]=dict(signal=x[0].copy(),occ=x[1].copy(),signed=item.signed,step=float(grid[0,0]))
            r.update(p=item.probability,parity=item.error,positive=item.display(x[1]>.1,'AD') is not None,
                     decile=xi.top(item.signed[x[1]>.1]) is not None)
        for kind,series in keys.items():
            info=describe(series,rows,net.threshold)
            info.update(maps(series,rows,arrays))
            groups_out[kind][person]=info
        print(f'Independent technical sessions · {n}/20 people · {time.monotonic()-begin:.1f} s',flush=True)
    scored=[r for r in rows if r['accepted']]
    scores=[r['p'] for r in scored]
    require(scores and len(scored)==sum(r['accepted'] for r in rows),'No accepted repeats')
    summary.update(n=len(rows),accepted=len(scored),failed=len(rows)-len(scored),
                   failures=dict(Counter(r['failure'] for r in rows if not r['accepted'])),
                   missing_positive=sum(not r['positive'] for r in scored),
                   missing_decile=sum(not r['decile'] for r in scored),
                   max_parity=max(r['parity'] for r in scored),
                   score_range=[min(scores),max(scores)],above=sum(s>=net.threshold for s in scores),
                   threshold=net.threshold,scanners=devices(rows),
                   contrast=compare(groups_out['cross'],groups_out['same']))
    for k,v in groups_out.items():
        summary[k]=aggregate(v)
    write_json(out/'records.json',dict(acquisitions=rows,groups=groups_out))
    write_json(out/'summary.json',dict(version='WHV-R1',signature=signature,summary=summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('tensors','run','source','prepared','out'):
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    evaluate(a.tensors,a.run,a.source,a.prepared,a.out)
