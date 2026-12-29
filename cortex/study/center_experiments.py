"""WHV-L1. Center-excluded model inspection and fixed-calibration ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from cortex import inference,networks
from cortex.study import (attribution,brainlat_prepare as prep,center_train as train,
                          center_lock as lock,center_report as clinical,center_networks as nets,
                          center_sampling as scheme,center_explain as probe,center_statistics as stats)
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


FOLDER='center-explanations'
PLAN=train.DOC.parent/'center-sensitivity.md'
KINDS=probe.SPATIAL
N=stats.REPS


def canonical(x):
    s=json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(s.encode()).hexdigest()


def pin(path,value):
    require(not path.is_symlink() and not path.with_suffix('.next').is_symlink(),'Unexpected link')
    canonical(value)
    if not path.exists():
        write_json(path,value)
    require(read(path)==value,'Existing result or specification changed')


def signature(root):
    out=root/train.FOLDER
    check=digest(out/'lock.json')
    require(check==(root/(out.name+'-selection.sha256')).read_text().strip(),
            'Missing independent L1 decision receipt')
    return dict(lock=check,plan=digest(PLAN),index=digest(root/prep.INPUT/'index.json'),
                inputs=digest(out/'omitted.json'),analysis=digest(Path(__file__)),
                code={v.__name__:digest(Path(v.__file__)) for v in
                      (inference,networks,attribution,prep,train,lock,clinical,nets,scheme,probe,stats)})


def models(out,proof,cuts,mask,kinds):
    require(mask in lock.CALIBRATE and set(kinds)<=set(nets.ARMS),'Unknown predictor selection')
    return {k:probe.Predictor(lock.members(out,proof,mask,k),k,cuts[str(mask)]['models'][k])
            for k in kinds}


def mask_for(group):
    m=scheme.ALL^scheme.group_key(group)
    require(group not in scheme.groups(m) and len(scheme.groups(m))==2,'Incorrect held-out group')
    return m


def subject(row,raw):
    group=row['origin']['center']
    mask=mask_for(group)
    i=row['i']
    sealed=raw[i][str(mask)]
    require(row['accepted']==all(k in sealed for k in KINDS),'Invalid omitted-case roster')
    header=dict(i=i,source=canonical(row),group=group,mask=mask,scores=canonical(sealed))
    if not row['accepted']:
        return header,dict(accepted=False,failure=row['failure'])
    return header,None


def map_case(root,out,predictors,row,raw):
    i=row['i']
    status=out/f'{i:03}.json'
    header,failure=subject(row,raw)
    require(not status.is_symlink(),'Unexpected review path')
    expected=raw[i][str(header['mask'])]
    if not status.exists():
        if failure is None:
            x=train.tensor(root,row)
            checks=probe.audit_case(predictors,x,expected,i)
            data=dict(accepted=True,**checks)
        else:
            data=failure
        pin(status,dict(header=header,result=data,check=canonical(data)))
    record=read(status)
    data=record['result']
    require(record==dict(header=header,result=data,check=canonical(data))
            and row['accepted']==data['accepted'],'Invalid center explanation receipt')
    if failure is None:
        for k in KINDS:
            m=predictors[k]
            require(data[k]['full']==m.pack(expected[k]) and
                    (data[k]['map'] is not None)==(m.net is not None),'Wrong reference score')
    else:
        require(data==failure,'Lost a failed input')
    return data


def estimate(values,counts):
    """Average the available observations, resampling the originally planned people."""
    valid=np.array([v is not None for v in values])
    a=np.array([0. if v is None else v for v in values],float)
    require(len(a)==counts.shape[1] and np.isfinite(a).all(),'Invalid audit measurement')
    sums=stats.weighted(counts,a)
    den=stats.weighted(counts,valid)
    return stats.ratio(sums,den),int(valid.sum())


def describe(values,counts):
    points,n=estimate(values,counts)
    x=np.array([v for v in values if v is not None],float)
    return dict(**stats.summary(points),n=n,missing=len(values)-n,
                minimum=float(x.min()) if n else None,maximum=float(x.max()) if n else None,
                median=float(np.median(x)) if n else None,
                sd=float(x.std(ddof=1)) if n>1 else None)


def path_get(obj,path):
    for token in path.split('.'):
        if not isinstance(obj,dict) or token not in obj:
            return None
        obj=obj[token]
    return obj


def column(data,path):
    return [path_get(r,path) for r in data]


def paths():
    a=['pool_difference','reconstruction','gradient.signal','gradient.intensity_inside',
       'gradient.other','map.parity','map.error','map.peak','map.positive',
       'map.profile.share','map.profile.positive','map.profile.decile',
       'map.profile.mask.outside','map.profile.mask.boundary','map.profile.mask.inside_boundary_fraction',
       'map.profile.mask.positive_fraction','full.raw','full.p','limited.raw','limited.p',
       'terms.intercept','terms.regional','terms.local','terms.global_term',
       'edit.count','edit.fraction','edit.low.tissue_mismatch','edit.low.occupancy_mismatch',
       'edit.random.tissue_mismatch','edit.random.occupancy_mismatch','edit.random.fraction']
    a.extend('edit.'+k+'.'+f for k in ('all','intensity') for f in
             ('relative','absolute','vs_low','high','random','low','dose','matched_dose'))
    return a


def difference(original,contrast,mode):
    require(len(original)==len(contrast) and mode in ('absolute','signed','flip'),'Invalid paired series')
    result=[]
    for a,b in zip(original,contrast,strict=True):
        if a is None or b is None:
            result.append(None)
        elif mode=='flip':
            require(type(a)==type(b)==bool,'Invalid call indicators')
            result.append(int(a!=b))
        else:
            result.append(abs(a-b) if mode=='absolute' else a-b)
    return result


def ablate(rows,kind,params,labels,ages,w):
    items=('full','limited')+(('without_local',) if kind=='V' else ())
    details={}
    curves={}
    for key in items:
        def data(field):
            return np.array(column(rows,kind+'.'+key+'.'+field),float)
        raw=dict(raw=data('raw'),p=data('p'),threshold=params['threshold'],balanced=params['balanced'])
        points,record=stats.assess(labels,ages,raw,w)
        curves[key]=points
        details[key]=record
        if key!='full':
            for component,mode in (('p','absolute'),('raw','absolute'),('call','flip')):
                a,b=[column(rows,kind+'.'+value+'.'+component) for value in ('full',key)]
                values=difference(a,b,mode)
                info=describe(values,w)
                if mode=='flip':
                    info.update(changed=sum(v for v in values if v is not None))
                record[component+'_change']=info
    return curves,details


def aggregate_group(records,rows,params,seed,reps=N):
    n=len(records)
    labels=np.array([row['origin']['y'] for row in records])
    ages=np.array([row['origin']['age'] for row in records],float)
    require(n==len(rows) and len(set(r['origin']['center'] for r in records))==1 and
            len(set(r['i'] for r in records))==n and
            all(r['accepted']==d['accepted'] for r,d in zip(records,rows,strict=True)),
            'Inconsistent participant grouping')
    w=stats.counts(labels,seed,reps)
    good=[row for row in rows if row['accepted']]
    per_model={}
    all_curves={}
    for kind in KINDS:
        fields={k:describe(column(rows,kind+'.'+k),w) for k in paths()}
        axes=[{k:sum(r[kind]['gradient']['axes'][j][k] for r in good)
               for k in ('planes','any','active')} for j in range(3)]
        require(len(good)==fields['full.raw']['n'] and
                all(0<=v['active']<=v['any']<=v['planes'] for v in axes),'Missing derivative record')
        curves,details=ablate(rows,kind,params[kind],labels,ages,w)
        per_model[kind]=dict(fields=fields,axes=axes,ablations=details)
        all_curves.update({kind+'_'+a:v for a,v in curves.items()})
    paired={k:describe(column(rows,'agreement.'+k),w) for k in ('rank','dice')}
    for field in ['map.profile.positive','map.profile.decile','map.profile.mask.outside',
                  'edit.all.relative','edit.intensity.relative','edit.all.absolute','edit.intensity.absolute']:
        values=difference(column(rows,'V.'+field),column(rows,'E.'+field),'signed')
        paired['V-E.'+field]=describe(values,w)
    table=dict(n=n,scored=len(good),models=per_model,paired=paired)
    return table,all_curves


def summarize(records,results,cuts,reps=N):
    require(len(records)==len(results) and list(range(len(results)))==[r['i'] for r in records],
            'Unmatched record set')
    groups={}
    curves={}
    pairs=(('V_full','V_limited'),('V_full','V_without_local'),('E_full','E_limited'))
    for j,name in enumerate(prep.GROUPS):
        cases=[r for r in records if r['origin']['center']==name]
        data=[results[r['i']] for r in cases]
        params=cuts[str(mask_for(name))]['models']
        t,v=aggregate_group(cases,data,params,1091+j,reps)
        groups[name]=dict(**t,classification=stats.summarize(v,pairs))
        curves[name]=v
    overall=stats.summarize(stats.average(curves,prep.GROUPS),pairs)
    return dict(groups=groups,overall=overall,reps=reps)


def run(root):
    start=time.monotonic()
    out=root/FOLDER
    private(out)
    torch.set_num_threads(2)
    code=signature(root)
    pin(out/'method.json',code)
    where=root/train.FOLDER
    obj,proof,records,raw=lock.verify(root,where)
    cuts=obj['calibrations']
    heads={name:models(where,proof,cuts,mask_for(name),KINDS) for name in prep.GROUPS}
    rows=[]
    for i,r in enumerate(records):
        name=r['origin']['center']
        require(i==r['i'],'Displaced assignment')
        rows.append(map_case(root,out,heads[name],r,raw))
        if (i+1)%10==0:
            print('L1 · center-excluded explanation',i+1,'of',len(records),flush=True)
    summary=summarize(records,rows,cuts)
    require(signature(root)==code and len(records)==prep.SIZE,'Changed inputs or source')
    pin(out/'summary.json',dict(method=code,observations=canonical(rows),**summary))
    print('L1 explanation summary verified for',len(rows),'records in',
          round(time.monotonic()-start,1),'s',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
