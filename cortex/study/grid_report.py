"""WHV-L5. Coverage, paired omitted-center comparisons and projection sensitivity."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cortex.study import (center_report as earlier, center_statistics as stats,
                          grid_training as job, transformer_report as audit)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


CENTERS=job.groups.GROUPS
METHODS=job.head.METHODS
BASELINES=('J','V')
OTHERS=tuple(k+'_display' for k in METHODS)
FOCUS=(('Form','Volume'),('Guard','Form'),('Guard','Volume'),('Form','J'),('Guard','V'))
CONTRASTS=FOCUS+tuple((a+'_display',b+'_display') for a,b in FOCUS[:3])+tuple(
    (k+'_display',k) for k in METHODS)


def assemble(rows,locked,prior):
    eligible=job.subset(rows,locked['failures'])
    features=[None if v is None else np.array(v,'d') for v in locked['profiles']]
    raw=job.omitted(eligible,features,locked['models'])
    require(raw==locked['raw'] and job.calibrate(eligible,raw)==locked['calibrations'],
            'Unexpected grid prediction or policy')
    cases={}
    for group in CENTERS:
        key=str(job.groups.ALL^job.groups.group_key(group))
        rules=locked['calibrations'][key]
        ids=[i for i,r in enumerate(rows) if r['origin']['center']==group]
        y=np.array([rows[i]['origin']['y'] for i in ids],int)
        age=np.array([rows[i]['origin']['age'] for i in ids],'d')
        expected=prior[group]
        require(ids==expected['ids'] and np.array_equal(y,expected['y']) and
                np.array_equal(age,expected['age']) and
                not set(ids)&set(i for i,_ in rules['source']), 'Incorrect comparison group')
        models={k:expected['models'][k] for k in BASELINES}
        original=np.array([rows[i]['accepted'] for i in ids])
        included=np.array([eligible[i]['accepted'] for i in ids])
        require((~included|original).all() and all(np.array_equal(np.isfinite(v['raw']),original)
                for v in models.values()),'Altered prior coverage')
        for name in METHODS:
            for grid,out in enumerate((name,name+'_display')):
                values=[job.score(raw[i],key,name,grid) for i in ids]
                item=earlier.decode(values,rules['models'][name])
                require(np.array_equal(np.isfinite(item['raw']),included),
                        'Projection changed eligibility')
                models[out]=item
        if group=='Besga':
            for k in METHODS:
                for field in ('raw','p'):
                    require(np.array_equal(models[k][field],models[k+'_display'][field],equal_nan=True),
                            'Identity projection changed a score')
        cases[group]=dict(ids=ids,y=y,age=age,models=models,accepted=included)
    return cases


def restrict(cases):
    """Keep only jointly eligible cases. No change to calibration or cutoffs."""
    data={}
    for group,source in cases.items():
        ok=source['accepted']
        require(set(source['y'][ok])=={0,1},'Cannot form common-coverage comparison')
        models={name:dict(item,p=item['p'][ok],raw=item['raw'][ok])
                for name,item in source['models'].items()}
        data[group]=dict(ids=[i for i,k in zip(source['ids'],ok,strict=True) if k],
                         y=source['y'][ok],age=source['age'][ok],models=models,
                         accepted=np.ones(int(ok.sum()),bool))
    return data


def drift(original,other,draws):
    native,t=stats.decision(original,'threshold')
    display,v=stats.decision(other,'threshold')
    valid=np.isfinite(native)
    require(t==v and np.array_equal(valid,np.isfinite(display)) and
            original['balanced']==other['balanced'] and len(native)==draws.shape[1],
            'Both representations require the same cutoff and coverage')
    delta=display-native
    called=valid if t is not None else np.zeros_like(valid)
    up=np.zeros_like(valid)
    down=np.zeros_like(valid)
    if t is not None:
        up=valid & (native<t) & (display>=t)
        down=valid & (native>=t) & (display<t)
        require(not (up&down).any(),'A decision changed in both directions')
    totals=stats.weighted(draws,valid)
    def change(values,ok):
        return stats.ratio(stats.weighted(draws,np.where(ok,values,0.)),stats.weighted(draws,ok))
    out=dict(shift=change(delta,valid),absolute=change(abs(delta),valid),
             flips=change(up|down,called),coverage=totals/len(valid))
    record=dict(n=len(valid),paired=int(valid.sum()),decisions=int(called.sum()),
                higher=int(up.sum()) if t is not None else None,
                lower=int(down.sum()) if t is not None else None,
                largest=float(abs(delta[valid]).max()) if valid.any() else None)
    if called.any():
        require(abs(out['flips'][0]-(up|down).sum()/called.sum())<1.e-12,'Different crossings')
    return out,record


def compare(cases,reps):
    by_group,shifts,results,sensitivity={},{},{},{}
    for j,group in enumerate(CENTERS):
        row=cases[group]
        y=row['y']
        draws=stats.counts(y,85791+j,reps)
        by_group[group],shifts[group]={},{}
        details,counts={},{}
        methods=row['models']
        require(set(methods)==set(METHODS+OTHERS+BASELINES),'Missing comparison')
        for k,item in methods.items():
            summary,detail=stats.assess(y,row['age'],item,draws)
            audit.point_check(y,item,detail,summary)
            by_group[group][k]=summary
            details[k]=detail
        for k in METHODS:
            shifts[group][k],counts[k]=drift(methods[k],methods[k+'_display'],draws)
        # All numerical comparisons use the same paired rows. If a calibration
        # is unavailable one model has all missing scores and a difference is missing.
        masks=[np.isfinite(methods[k]['p']) for k in METHODS]
        for mask in masks:
            require(not mask.any() or np.array_equal(mask,row['accepted']),
                    'Calibrated shift denominators differ')
        results[group]=dict(**stats.summarize(by_group[group],CONTRASTS),detail=details,
                            people=len(y),ad=int(y.sum()),cn=int(len(y)-y.sum()))
        sensitivity[group]=dict(**stats.summarize(shifts[group],FOCUS[:3]),detail=counts)
    for key,names in [('overall',CENTERS),('brainlat',CENTERS[1:])]:
        results[key]=stats.summarize(stats.average(by_group,names),CONTRASTS)
        sensitivity[key]=stats.summarize(stats.average(shifts,names),FOCUS[:3])
    return results,sensitivity


def reference(results,prior):
    for group in (*CENTERS,'overall','brainlat'):
        for k in BASELINES:
            require(results[group]['models'][k]==prior[group]['models'][k],
                    'Original baseline statistics changed')
            if group in CENTERS:
                require(results[group]['detail'][k]==prior[group]['detail'][k],
                        'Original baseline counts changed')


def criteria(results,sensitivity):
    def no_collapse(k):
        return all(results[g]['detail'][name]['threshold'] is not None and
                   not results[g]['detail'][name]['threshold']['collapsed']
                   for g in CENTERS for name in (k,k+'_display'))

    def coverage(k):
        return all(results[g]['detail'][k][f]>=results[g]['detail'][ref][f]
                   for g in CENTERS for ref in ('J','V') for f in ('raw_scored','calibrated'))

    def lower_positive(diff):
        return diff['ci'] is not None and diff['ci'][0]>0 and diff['valid']==diff['total']

    def nonnegative_point(diff):
        return diff['estimate'] is not None and diff['estimate']>=0.

    overall=results['overall']['contrasts']
    shape=overall['Form-Volume']
    contrast=sensitivity['brainlat']['contrasts']['Guard-Form']['absolute']
    increase=lower_positive(shape['balanced_accuracy'])
    advantage=contrast['ci'] is not None and contrast['ci'][1]<0 and contrast['valid']==contrast['total']
    form=dict(increase=increase,coverage=coverage('Form'),varied=no_collapse('Form'),
              ranking=nonnegative_point(shape['auroc']))
    guard=dict(smaller=advantage,coverage=coverage('Guard'),varied=no_collapse('Guard'),
               accuracy=nonnegative_point(overall['Guard-Form']['balanced_accuracy']))
    return dict(shape=form,stability=guard,shape_priority=all(form.values()),
                stability_priority=all(guard.values()),external_validation=False)


def check_reference(root):
    parent=root/job.train.FOLDER
    twin=root/(job.train.FOLDER+'-repeat')
    report=read(parent/'repeated.json')
    locks=[digest(path/'lock.json') for path in (parent,twin)]
    require(report['locks']==locks and report['n']==job.train.N_FITS and
            report['controls']==len(job.groups.SPLITS)*len(job.groups.CONTROLS) and
            all((root/(path.name+'-selection.sha256')).read_text().strip()==sha
                for path,sha in zip((parent,twin),locks,strict=True)) and
            not (parent/'lock.json').samefile(twin/'lock.json'),
            'Missing or inconsistent L1 reproduction check')
    return locks[0]


def version(root):
    parent=root/job.train.FOLDER
    folder=root/job.FOLDER
    return dict(related=check_reference(root),reference=digest(parent/'results/clinical.json'),
                parent_repeat=digest(parent/'repeated.json'),models=digest(folder/'lock.json'),
                repeat=digest(folder/'repeated.json'),method=digest(Path(__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in (earlier,job,stats,audit)},
                reps=stats.REPS)


def run(root):
    proof=version(root)
    parent,_,rows,raw=job.base.verify(root,root/job.train.FOLDER)
    prior=earlier.assemble(rows,raw,parent['calibrations'])
    known=read(root/job.train.FOLDER/'results/clinical.json')
    require(known['method']['lock']==proof['related'] and known['method']['repeats']==proof['reps']
            and known['method']['code']==digest(Path(earlier.__file__)) and
            known['method']['statistics']==digest(Path(stats.__file__)),'Incorrect L1 source')
    locked=job.check(root)
    cases=assemble(rows,locked,prior)
    results,sensitivity=compare(cases,stats.REPS)
    reference(results,known['results'])
    common,_=compare(restrict(cases),stats.REPS)
    counts={group:dict(Counter(locked['failures'][i] or 'accepted' for i in z['ids']))
            for group,z in cases.items()}
    require(sum(sum(c.values()) for c in counts.values())==len(rows) and
            proof==version(root) and locked==job.check(root),'Input or group changed')
    report=dict(method=proof,results=results,common=common,drift=sensitivity,counts=counts,
                criteria=criteria(results,sensitivity))
    dest=root/job.FOLDER/'results'
    private(dest)
    job.cache.store(dest/'clinical.json',report)
    print('Grid study checked all 21 models and both fields for',len(rows),'planned records.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
