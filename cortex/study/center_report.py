"""WHV-L1. Retrospective internal comparisons after the training seal."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from cortex import inference
from cortex.study import (brainlat_prepare as prep, center_train as train, center_lock as lock,
                          center_statistics as report, center_sampling as scheme,
                          center_networks as models, freeze, statistics)
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


def decode(raw,method):
    z=[lock.value(v) for v in raw]
    p=[lock.probability(v,method) for v in raw]
    return dict(raw=np.array(z),p=np.array(p),threshold=method['threshold'],balanced=method['balanced'])


def assemble(records,raw,cuts):
    lock.confirm_raw(records,raw)
    require(cuts==lock.compute(records,raw),'Changed decision rules')
    cases={}
    for group in prep.GROUPS:
        bit=scheme.group_key(group)
        pair=str(scheme.ALL^bit)
        params=cuts[pair]
        ids=[i for i,row in enumerate(records) if row['origin']['center']==group]
        require(not set(ids)&set(i for i,m in params['source']),'Calibration includes omitted center')
        origin=[records[i]['origin'] for i in ids]
        methods={}
        for name in lock.ALL_KINDS:
            score=[raw[i][pair].get(name) for i in ids]
            methods[name]=decode(score,params['models'][name])
        cases[group]=dict(y=np.array([r['y'] for r in origin]),ids=ids,
                          age=np.array([r['age'] for r in origin],'d'),models=methods)
    return cases


def historical(root,cases,records):
    check=freeze.verify_lock(root/'tensors',root/'run')
    require(check['candidate']=='E' and digest(root/'run/lock.json')==
            (root/'selection.sha256').read_text().strip(),'Wrong reference')
    benchmark=inference.Ensemble.load(root/'run/frozen/E.pt',check['arms']['E']['sha256'])
    for group in prep.GROUPS:
        if group=='Besga':
            continue
        c=cases[group]
        p,z=[],[]
        for i in c['ids']:
            r=records[i]
            require(group==r['origin']['center'] and group in prep.release.SELECTED,
                    'No in-sample comparison')
            if r['accepted']:
                prob,values=benchmark.predict(train.tensor(root,r))
                require(values.shape==(1,3) and 0<=prob[0]<=1,'Incorrect old model output')
                p.append(float(prob[0]))
                z.append(lock.value(values[0].tolist()))
            else:
                p.append(np.nan)
                z.append(np.nan)
        c['models']['P1']=dict(raw=np.array(z),p=np.array(p),threshold=benchmark.threshold,balanced=None)
    require('P1' not in cases['Besga']['models'],'P1 cannot be evaluated on original training images')


def subset(data,flag):
    flag=np.asarray(flag)
    require(flag.dtype==bool and flag.shape==data['y'].shape,'Incorrect subgroup membership')
    result={}
    for kind,v in data['models'].items():
        result[kind]=dict(v,raw=v['raw'][flag],p=v['p'][flag])
    return dict(ids=[i for i,ok in zip(data['ids'],flag,strict=True) if ok],
                y=data['y'][flag],age=data['age'][flag],models=result)


def age_limit(cases):
    limited={}
    for group,data in cases.items():
        sub=subset(data,(data['age']>=60)&(data['age']<=85))
        if set(sub['y'])!={0,1}:
            return None
        limited[group]=sub
    return limited


def groups(records,data):
    origins=[records[i]['origin'] for i in data['ids']]
    a=data['age']
    sets={'age':np.where(a>=75,'75_or_older','under_75')}
    for k in ('sex','field','vendor','original_code'):
        sets[k]=np.asarray([r.get(k) or 'unknown' for r in origins])
    return sets


def demographics(records,data,limit=5):
    """One center at a time. Suppress all levels together when a class is sparse."""
    output={}
    for name,values in groups(records,data).items():
        unique=sorted(set(map(str,values)))
        if len(unique)<=1:
            output[name]={'unavailable':True}
            continue
        if any(int(np.sum((values==level)&(data['y']==v)))<limit
               for level in unique for v in (0,1)):
            output[name]={'suppressed':True}
            continue
        entries={}
        for level in unique:
            part=subset(data,values==level)
            results={}
            for k,item in part['models'].items():
                p,t=report.decision(item,'threshold')
                y=part['y']
                z=item['raw']
                ok=np.isfinite(z)
                results[k]=dict(coverage=float(ok.mean()),n=len(y),auroc=statistics.auc(y[ok],z[ok]),
                                clinical=statistics.evaluate(y,p,t) if t is not None else None)
            entries[level]=results
        output[name]=dict(groups=entries)
    return output


def seeds(records,raw,group,tab,cuts):
    mask=str(scheme.ALL^scheme.group_key(group))
    out={}
    for k in models.ARMS:
        ids=[i for i in tab['ids'] if records[i]['accepted']]
        labels=np.array([records[i]['origin']['y'] for i in ids])
        values=[raw[i][mask][k] for i in ids]
        v=np.asarray(values)
        params=cuts[mask]['models'][k]
        require(v.shape==(len(ids),3) and set(labels)=={0,1},'Invalid seed records')
        agreement=None
        if params['threshold'] is not None:
            calls=expit(v*params['slope']+params['offset'])>=params['threshold']
            agreement=float((calls==calls[:,:1]).all(axis=1).mean())
        out[k]=dict(n=len(ids),auroc=[statistics.auc(labels,r) for r in v.T],agreement=agreement,
                    mean_sd=float(v.std(axis=1).mean()))
    return out


def validation(cases,rows,raw,cuts):
    for group,data in cases.items():
        ids=data['ids']
        for k,record in data['models'].items():
            expected=np.array([rows[i]['accepted'] or k=='T_all' for i in ids])
            available=np.isfinite(record['raw'])
            require(np.array_equal(available,expected),'Incorrect prediction coverage')
            if record['threshold'] is not None:
                require(np.array_equal(available,np.isfinite(record['p'])),'Lost calibrated prediction')
            require(all(rows[i]['origin']['center']==group for i in ids),'Wrong center membership')
    return {group:dict(strata=demographics(rows,data),seeds=seeds(rows,raw,group,data,cuts))
            for group,data in cases.items()}


def flow(records):
    tables={}
    for name in prep.GROUPS:
        rows=[r for r in records if r['origin']['center']==name]
        ok=[r for r in rows if r['accepted']]
        require(ok and len(ok)+sum(not r['accepted'] for r in rows)==len(rows),'Invalid source flow')
        def total(v):
            return dict(n=len(v),ad=sum(r['origin']['y'] for r in v),
                        ages=np.percentile([r['origin']['age'] for r in v],[0,25,50,75,100]).tolist(),
                        sex=dict(Counter(r['origin'].get('sex') or 'unknown' for r in v)),
                        frames=dict(Counter(str(r['origin'].get('coded_frames','pilot')) for r in v)))
        tables[name]=dict(planned=total(rows),accepted=total(ok),
                          failures=dict(Counter(r['failure'] for r in rows if not r['accepted'])),
                          axes=np.sum([r['brain_axes'] for r in ok],axis=0).tolist(),
                          size=np.sum([r['shape'] for r in ok],axis=0).tolist(),
                          max_mass_error=max(r['mass_error'] for r in ok))
    return tables


def weights(records):
    result={}
    for key in scheme.SPLITS:
        subset=scheme.partition(records,key)
        y,center,age=scheme.parameters(records,subset)
        part={}
        for k in [False,True]:
            w=scheme.weight(y,center,age,k)
            part['adjusted' if k else 'ordinary']=dict(total=len(w),
                        effective=scheme.effective(w),min=float(w.min()),max=float(w.max()))
        result[str(key)]=part
    return result


def result(records,raw,lockfile,cases,reps):
    cuts=lockfile['calibrations']
    other=validation(cases,records,raw,cuts)
    tables=report.compare(cases,prep.GROUPS,reps)
    restricted=age_limit(cases)
    sensitivity=report.compare(restricted,prep.GROUPS,reps) if restricted is not None else None
    return dict(flow=flow(records),weights=weights(records),groups=other,results=tables,
                priority=report.priority(tables,prep.GROUPS),ages60to85=sensitivity)


def run(root):
    torch.set_num_threads(2)
    where=root/train.FOLDER
    obj,_,records,raw=lock.verify(root,where)
    cases=assemble(records,raw,obj['calibrations'])
    historical(root,cases,records)
    summary=result(records,raw,obj,cases,report.REPS)
    signature=dict(lock=digest(where/'lock.json'),pilot=digest(root/'run/lock.json'),
                   code=digest(Path(__file__)),statistics=digest(Path(report.__file__)),
                   repeats=report.REPS)
    path=where/'results'
    private(path)
    dest=path/'clinical.json'
    payload=dict(method=signature,**summary)
    if dest.exists():
        require(read(dest)==payload,'A prior result changed')
    else:
        write_json(dest,payload)
    print('Completed retrospective center comparisons for',len(records),'development people.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
