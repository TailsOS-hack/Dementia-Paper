"""WHV-L3. Check local evidence at constant scores and compare omitted groups."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cortex.study import (attribution as maps, center_report as earlier,
                          center_statistics as stats,local_training as job,
                          transformer_report as checks)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


CENTERS=job.groups.GROUPS
METHODS=job.head.METHODS
PRIOR=('J','V','E','R')
COMPARISONS=(('Pair','J'),('Pair','V'),('Pair','Signal'),('Signal','Shape'),
             ('Shape','Grid'),('Grid','J'),('Pair','R'),('Pair','E'))


def assemble(rows,lock,prior):
    features=[None if v is None else np.asarray(v,'d') for v in lock['profiles']]
    raw=job.omitted(rows,features,lock['models'])
    require(lock['raw']==raw and lock['calibrations']==job.calibrate(rows,raw),
            'Profile decisions could not be recovered')
    cases={}
    for group in CENTERS:
        key=str(job.groups.ALL^job.groups.group_key(group))
        rules=lock['calibrations'][key]
        idx=[i for i,r in enumerate(rows) if r['origin']['center']==group]
        y=np.array([rows[i]['origin']['y'] for i in idx])
        age=np.array([rows[i]['origin']['age'] for i in idx],'d')
        original=prior[group]
        require(idx==original['ids'] and np.array_equal(y,original['y']) and
                np.array_equal(age,original['age']) and
                not set(idx)&set(i for i,_ in rules['source']),
                'Incorrect pairing or training intersection')
        models={k:original['models'][k] for k in PRIOR}
        for k in METHODS:
            models[k]=earlier.decode([raw[i][key].get(k) for i in idx],rules['models'][k])
        accepted=np.array([rows[i]['accepted'] for i in idx])
        require(all(np.array_equal(np.isfinite(z['raw']),accepted) for z in models.values()),
                'Changed common coverage')
        cases[group]=dict(ids=idx,y=y,age=age,models=models)
    return cases


def compare(cases,reps):
    raw,tables={},{}
    for j,group in enumerate(CENTERS):
        row=cases[group]
        y=row['y']
        strata=stats.counts(y,85791+j,reps)
        raw[group],counts={},{}
        require(set(row['models'])==set(METHODS+PRIOR),'Missing comparison arm')
        for k,item in row['models'].items():
            vector,detail=stats.assess(y,row['age'],item,strata)
            checks.point_check(y,item,detail,vector)
            raw[group][k]=vector
            counts[k]=detail
        tables[group]=dict(**stats.summarize(raw[group],COMPARISONS),detail=counts,
                           people=len(y),ad=int(y.sum()),cn=int(len(y)-y.sum()))
    for name,groups in (('overall',CENTERS),('brainlat',CENTERS[1:])):
        tables[name]=stats.summarize(stats.average(raw,groups),COMPARISONS)
    return tables


def criteria(tables):
    def superior(k):
        v=tables['overall']['contrasts']['Pair-'+k]['balanced_accuracy']
        return v['ci'] is not None and v['ci'][0]>0 and v['valid']==v['total']
    coverage=varied=targets=True
    for g in CENTERS:
        methods=tables[g]['detail']
        a=methods['Pair']
        c=a['threshold']
        coverage &= all(a[f]>=methods[k][f] for f in ('raw_scored','calibrated') for k in ('V','J'))
        varied &= c is not None and not c['collapsed']
        targets &= c is not None and all(c[t]>=.85 and c[t+'_ci'][0]>=.8
                                        for t in ('sensitivity','specificity'))
    return dict(above_J=superior('J'),above_V=superior('V'),coverage=coverage,
                varied=varied,class_goals=targets,external_validation=False)


def map_checks(root,rows,lock):
    items=[]
    for i,r in enumerate(rows):
        group=r['origin']['center']
        if not r['accepted']:
            items.append(dict(i=i,center=group,valid=False))
            continue
        key=str(job.groups.ALL^job.groups.group_key(group))
        fit=lock['models'][key]
        require(i not in fit['indices'],'Training image in map evaluation')
        x=job.train.tensor(root,r)
        data=np.asarray(lock['profiles'][i],'d')
        model=fit['models']['Pair']
        a,b,c=job.fields.maps(x,data,model)
        require(abs(lock['raw'][i][key]['Pair'][0]-c['raw'])<1.e-9,
                'Map and excluded score differ')
        keep=x[1]>.1
        require(keep.any(),'No support for comparison')
        enough=[maps.top(v[keep]) is not None for v in (a,b)]
        c.update(**maps.agreement(a,b,keep),valid=True,i=i,center=group,local=enough[0],
                 diffuse=enough[1],zero=[int(np.count_nonzero(v)==0) for v in (a,b)],
                 difference=float(np.abs(a-b).sum()))
        items.append(c)
        if (i+1)%25==0:
            print('L3 · checked both spatial sums to record',i+1,'of',len(rows),flush=True)
    return items


def map_summary(items):
    groups={}
    for g in ('all',*CENTERS):
        sample=[r for r in items if g=='all' or r['center']==g]
        ok=[r for r in sample if r['valid']]
        require(ok,'No maps available')
        contrib=np.asarray([r['blocks'] for r in ok])
        fields={}
        for k in ('rank','dice','difference'):
            values=[r[k] for r in ok if r[k] is not None]
            fields[k]=dict(n=len(values),mean=float(np.mean(values)) if values else None,
                           median=float(np.median(values)) if values else None)
        groups[g]=dict(planned=len(sample),scored=len(ok),max_error=max(r['error'] for r in ok),
                       absolute=np.abs(contrib).mean(0).tolist(),signed=contrib.mean(0).tolist(),
                       local=sum(r['local'] for r in ok),diffuse=sum(r['diffuse'] for r in ok),
                       zero=np.sum([r['zero'] for r in ok],axis=0).tolist(),**fields)
    return groups


def version(root):
    path=root/job.train.FOLDER
    target=root/job.FOLDER
    return dict(related=digest(path/'lock.json'),source=digest(path/'results'/'clinical.json'),
                models=digest(target/'lock.json'),repeat=digest(target/'repeated.json'),
                code=digest(Path(__file__)),modules={m.__name__:digest(Path(m.__file__))
                for m in (earlier,maps,job,stats,checks)},reps=stats.REPS)


def run(root):
    proof=version(root)
    base,_,rows,raw=job.base.verify(root,root/job.train.FOLDER)
    old=earlier.assemble(rows,raw,base['calibrations'])
    reference=read(root/job.train.FOLDER/'results'/'clinical.json')
    require(reference['method']['lock']==proof['related'] and
            reference['method']['repeats']==proof['reps'] and
            reference['method']['code']==digest(Path(earlier.__file__)) and
            reference['method']['statistics']==digest(Path(stats.__file__)),'L1 study changed')
    lock=job.check(root)
    cases=assemble(rows,lock,old)
    results=compare(cases,stats.REPS)
    checks.baseline_check(results,reference['results'])
    small=earlier.age_limit(cases)
    aged=compare(small,stats.REPS) if small is not None else None
    require((aged is None)==(reference['ages60to85'] is None),'Age coverage differs')
    if aged is not None:
        checks.baseline_check(aged,reference['ages60to85'])
    strata={g:earlier.demographics(rows,cases[g]) for g in CENTERS}
    items=map_checks(root,rows,lock)
    require(version(root)==proof and job.check(root)==lock,'Changed inputs')
    out=root/job.FOLDER/'results'
    private(out)
    job.cache.store(out/'maps.json',items)
    report=dict(method=proof,results=results,ages60to85=aged,groups=strata,
                criteria=criteria(results),maps=map_summary(items),evidence=digest(out/'maps.json'))
    job.cache.store(out/'clinical.json',report)
    print('Verified spatial identities, reference results and age comparisons for',len(rows),'records.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
