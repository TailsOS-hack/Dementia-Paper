"""WHV-L13. Omitted-group estimates, change of context and conservation checks."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_capture as cache, center_report as previous,
                          center_statistics as stats, transformer_report as cross,
                          neighborhood_lock as lock, neighborhood_probe as probe)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


CENTERS = lock.groups.GROUPS
FOLDER = 'neighborhood-results'
FOCUS = (('Near','Set'), ('Near','Labels'), ('Near','J'), ('Near','E'),
         ('Set','J'), ('Labels','J'))
STABILITY = (('Near','Set'), ('Near','Labels'))


def version(root):
    folder=root/lock.train.FOLDER
    proof=read(folder/'repeated.json')
    locks=[digest(lock.destinations(root,b)[0]/'lock.json') for b in (False,True)]
    origins=[digest(lock.destinations(root,b)[1]/'lock.json') for b in (False,True)]
    check=root/lock.vtrain.FOLDER/'repeated.json'
    require(proof['locks']==locks and proof['n']==lock.train.COUNT and
            proof['source']==digest(Path(lock.__file__)) and read(check)['locks']==origins,
            'Both L1 and L13 training repetitions are required')
    files=root/lock.vtrain.FOLDER/'results'
    data=read(files/'recheck.json')
    require(data['method']['lock']==origins[0] and data['source']==digest(files/'clinical.json'),
            'Earlier estimates not verified')
    return dict(name='WHV-L13', source=digest(Path(__file__)), lock=locks, whole=origins,
                both=digest(folder/'repeated.json'), previous=digest(check),
                reference=digest(files/'recheck.json'), draws=stats.REPS,
                scripts={m.__name__:digest(Path(m.__file__)) for m in (probe,lock,previous,cross,stats)})


def excluded(center):
    return str(lock.groups.ALL ^ lock.groups.group_key(center))


def arrange(rows,values,recipes):
    require(len(rows)==len(values) and all(i==r['i'] for i,r in enumerate(rows)),
            'Unexpected recording order')
    trials={}
    for g in CENTERS:
        key=excluded(g)
        method=recipes[key]
        ids=[i for i,r in enumerate(rows) if r['origin']['center']==g]
        require(method['mask']==int(key) and method['source']==lock.base.composition(rows,int(key))
                and not set(ids)&{i for i,_ in method['source']},'Own group among calibration records')
        ok=np.array([rows[i]['accepted'] for i in ids],bool)
        people=[rows[i]['origin'] for i in ids]
        models={}
        for kind in lock.ARMS:
            raw=[values[i][key].get(kind) for i in ids]
            models[kind]=previous.decode(raw,method['models'][kind])
            finite=np.isfinite(models[kind]['raw'])
            require(np.array_equal(finite,ok),
                    'Changed development denominator')
        trials[g]=dict(ids=ids,y=np.array([r['y'] for r in people],int),
                       age=np.array([r['age'] for r in people],'d'),ok=ok,models=models)
    require(sorted(i for case in trials.values() for i in case['ids'])==list(range(len(rows))),
            'Unrecognized group')
    return trials


def measure(trials,reps=stats.REPS):
    all_groups,estimates={},{}
    for j,g in enumerate(CENTERS):
        v=trials[g]
        y,age=v['y'],v['age']
        draws=stats.counts(y,85791+j,reps)
        models,details={},{}
        for name,record in v['models'].items():
            scores,raw=stats.assess(y,age,record,draws)
            cross.point_check(y,record,raw,scores)
            common=np.where(v['ok'],record['raw'],np.nan)
            joint,counts=stats.pair_ranks(y,common,age,draws)
            require(np.array_equal(joint,scores['auroc'],equal_nan=True),
                    'Unpaired spatial comparisons')
            scores['joint']=joint
            raw['joint_pairs']=counts
            models[name]=scores
            details[name]=raw
        require(len({d['joint_pairs']['pairs'] for d in details.values()})==1,
                'Different ranking pairs')
        all_groups[g]=models
        estimates[g]=dict(**stats.summarize(models,FOCUS),detail=details,
                          people=len(y),ad=int(y.sum()),cn=int(len(y)-y.sum()))
    for name,groups in [('overall',CENTERS), ('brainlat',CENTERS[1:])]:
        estimates[name]=stats.summarize(stats.average(all_groups,groups),FOCUS)
    return estimates


def check_previous(estimates,earlier):
    for group,item in estimates.items():
        for k in lock.REFERENCES:
            source=earlier[group]
            actual=item['models'][k]
            require({a:v for a,v in actual.items() if a!='joint'}==source['models'][k],
                    'Original reference estimates changed')
            if group in CENTERS:
                counts=item['detail'][k]
                require({a:v for a,v in counts.items() if a!='joint_pairs'}==source['detail'][k],
                        'Original reference decisions changed')


def stability(trials,items,reps=stats.REPS):
    by_group,table={},{}
    for j,g in enumerate(CENTERS):
        v=trials[g]
        ids=[i for i,ok in zip(v['ids'],v['ok'],strict=True) if ok]
        require(all(items[i]['i']==i for i in ids) and
                all((items[i] is not None)==bool(ok)
                    for i,ok in zip(v['ids'],v['ok'],strict=True)), 'Unmatched change records')
        draws=stats.counts(v['y'],85791+j,reps)[:,v['ok']]
        size=draws.sum(1)
        models,counts={},{}
        for k in lock.nets.ARMS:
            cases=[items[i]['arms'][k] for i in ids]
            values=v['models'][k]['raw'][v['ok']]
            require(ids and np.array_equal(values,[c['original'] for c in cases])
                    and np.array_equal(v['models']['J']['raw'][v['ok']],[c['baseline'] for c in cases]),
                    'Changed reference for change test')
            def average(row):
                a=np.asarray(row,'d')
                require(a.shape==(len(ids),) and np.isfinite(a).all(), 'Unpaired cases')
                return stats.ratio(stats.weighted(draws,a),size)
            models[k]=dict(magnitude=average(abs(values-v['models']['J']['raw'][v['ok']])),
                           net=average([c['net'] for c in cases]))
            meta=dict(valid=len(cases),errors={key:max(c['errors'][key] for c in cases)
                      for key in ('gradient','field','reconstruction','combined')})
            for key in (*probe.VARIANTS,'all') if k=='Set' else probe.VARIANTS:
                rows=[c['changes'][key] for c in cases]
                meta[key]=dict(crossed=sum(int(r['flip']) for r in rows),
                               peak=max(r['absolute'] for r in rows),worst=max(r['worst'] for r in rows))
                if key!='all':
                    models[k][key]=average([r['absolute'] for r in rows])
                    models[k][key+'_crossings']=average([r['flip'] for r in rows])
                    models[k][key+'_signed']=average([r['change'] for r in rows])
            counts[k]=meta
        by_group[g]=models
        table[g]=dict(**stats.summarize(models,STABILITY),counts=counts)
    table['overall']=stats.summarize(stats.average(by_group,CENTERS),STABILITY)
    return table


def interpret(one,two):
    """This step can rule out advancement. It can never establish technical stability."""
    def trial(summary):
        ranking=summary['results']['overall']['contrasts']
        def positive(key):
            s=ranking[key]['joint']
            return bool(s['ci'] and s['ci'][0]>0 and s['valid']==s['total'])
        cases=[summary['results'][g]['detail'] for g in CENTERS]
        return dict(over_set=positive('Near-Set'),over_offset=positive('Near-J'),
                    coverage=all(r['Near']['raw_scored']==r['J']['raw_scored'] for r in cases),
                    both_classes=all(r['Near']['zero'] is not None
                                     and not r['Near']['zero']['collapsed'] for r in cases))
    signs=[]
    for contrast in ('Near-Set','Near-J','Near-Labels'):
        a,b=[x['results']['overall']['contrasts'][contrast]['joint']['estimate'] for x in (one,two)]
        signs.append(a is not None and b is not None and np.sign(a)==np.sign(b))
    directions=all(signs)
    a,b=trial(one),trial(two)
    return dict(first=a,second=b,directions=directions,
                ranking_and_support=all(a.values()) and all(b.values()) and directions,
                technical_comparison_required=True,external_validation=False,replace_application=False)


def replay(root,repeat):
    out,_=lock.destinations(root,repeat)
    frozen,proof,rows,x,raw=lock.verify(root,repeat)
    cases=arrange(rows,raw['scores'],frozen['calibrations'])
    estimates=measure(cases)
    if not repeat:
        source=root/lock.vtrain.FOLDER/'results'/'clinical.json'
        check_previous(estimates,read(source)['results'])
    model={g:{k:lock.members(out,proof,int(excluded(g)),k) for k in lock.nets.ARMS}
           for g in CENTERS}
    folder=root/FOLDER/('second' if repeat else 'first')
    require(not folder.is_symlink(),'Unexpected private field directory')
    private(folder)
    items=[]
    for i,r in enumerate(rows):
        if r['accepted']:
            g=r['origin']['center']
            key=excluded(g)
            v=raw['scores'][i][key]
            item=probe.probe(folder,i,model[g],r,x[i],raw['corrections'][i][key],v)
        else:
            item=None
        items.append(item)
        if (i+1)%20==0:
            print('L13 · signed fields and context changes',i+1,'of',len(rows),flush=True)
    count=sum(r is not None for r in items)
    names={f'{i:03}' for i,item in enumerate(items) if item is not None}
    require(all({v.stem for v in folder.glob('*'+ext)}==names for ext in ('.npz','.json')),
            'Unaccounted correction field receipts')
    returns=stability(cases,items)
    return dict(results=estimates,changes=returns,fields=count,
                cases=[digest(folder/f'{i:03}.json') if item else None for i,item in enumerate(items)])


def main(root):
    torch.set_num_threads(2)
    out=root/FOLDER
    require(not out.is_symlink(),'Unexpected private results directory')
    private(out)
    stamp=version(root)
    cache.store(out/'method.json',stamp)
    a=replay(root,False)
    b=replay(root,True)
    quality=interpret(a,b)
    require(version(root)==stamp,'Analysis inputs changed')
    cache.store(out/'summary.json',dict(method=stamp,first=a,second=b,criteria=quality))
    print('L13 · completed both repetitions, context checks and all comparisons.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    main(cli.parse_args().root)
