"""WHV-L11. Independent-group development estimates, placement tests and field sums."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_capture as cache, center_report as previous,
                          center_statistics as stats, transformer_report as cross,
                          temporal_lock as lock, temporal_probe as probe)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


CENTERS = lock.groups.GROUPS
FOLDER = 'temporal-results'
FOCUS = (('FullFine','FullCoarse'), ('FullFine','V'), ('FullCoarse','V'),
         ('Fine','Coarse'), ('FullFine','Fine'), ('FullCoarse','Coarse'))
STABILITY = (('Fine','Coarse'),)


def version(root):
    folder=root/lock.train.FOLDER
    proof=read(folder/'repeated.json')
    locks=[digest(lock.destinations(root,b)[0]/'lock.json') for b in (False,True)]
    origins=[digest(lock.destinations(root,b)[1]/'lock.json') for b in (False,True)]
    check=root/lock.vtrain.FOLDER/'repeated.json'
    require(proof['locks']==locks and proof['n']==lock.train.COUNT and
            proof['source']==digest(Path(lock.__file__)) and read(check)['locks']==origins,
            'Both L1 and L11 training repetitions are required')
    files=root/lock.vtrain.FOLDER/'results'
    data=read(files/'recheck.json')
    require(data['method']['lock']==origins[0] and data['source']==digest(files/'clinical.json'),
            'Earlier estimates not verified')
    return dict(name='WHV-L11', source=digest(Path(__file__)), lock=locks, whole=origins,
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
            require((~ok|finite).all() if kind=='V' else np.array_equal(finite,ok),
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
            if name!='V':
                require(np.array_equal(joint,scores['auroc'],equal_nan=True),
                        'Unpaired local comparisons')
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
        source=earlier[group]
        actual=item['models']['V']
        require({k:v for k,v in actual.items() if k!='joint'}==source['models']['V'],
                'Original whole-volume estimates changed')
        if group in CENTERS:
            counts=item['detail']['V']
            require({k:v for k,v in counts.items() if k!='joint_pairs'}==source['detail']['V'],
                    'Original decisions changed')


def stability(trials,items,reps=stats.REPS):
    by_group,table={},{}
    for j,g in enumerate(CENTERS):
        v=trials[g]
        ids=[i for i,ok in zip(v['ids'],v['ok'],strict=True) if ok]
        require(all(items[i]['i']==i for i in ids) and
                all((items[i] is not None)==bool(ok)
                    for i,ok in zip(v['ids'],v['ok'],strict=True)), 'Unmatched shift records')
        draws=stats.counts(v['y'],85791+j,reps)[:,v['ok']]
        size=draws.sum(1)
        models,counts={},{}
        for k,combination in lock.JOINT.items():
            cases=[items[i]['arms'][k] for i in ids]
            values=v['models'][combination]['raw'][v['ok']]
            require(ids and np.array_equal(values,[c['original'] for c in cases]),
                    'Changed reference for placement test')
            maxima=np.array([c['largest'] for c in cases])
            flips=np.array([c['flip'] for c in cases])
            require(np.isfinite(maxima).all() and (maxima>=0).all() and flips.dtype==bool,
                    'Invalid placement record')
            models[k]=dict(worst=stats.ratio(stats.weighted(draws,maxima),size),
                           flips=stats.ratio(stats.weighted(draws,flips),size))
            counts[k]=dict(valid=len(cases),crossed=int(flips.sum()),peak=float(maxima.max()),
                           errors={key:max(c['errors'][key] for c in cases)
                                   for key in ('gradient','field','logit','combined')})
        by_group[g]=models
        table[g]=dict(**stats.summarize(models,STABILITY),counts=counts)
    table['overall']=stats.summarize(stats.average(by_group,CENTERS),STABILITY)
    return table


def interpret(one,two):
    def trial(summary):
        ranking=summary['results']['overall']['contrasts']
        def positive(key):
            s=ranking[key]['joint']
            return bool(s['ci'] and s['ci'][0]>0 and s['valid']==s['total'])
        cases=[summary['results'][g]['detail'] for g in CENTERS]
        drift=summary['placement']['overall']['contrasts']['Fine-Coarse']['worst']
        return dict(over_coarse=positive('FullFine-FullCoarse'),over_whole=positive('FullFine-V'),
                    coverage=all(r['FullFine']['raw_scored']==r['V']['raw_scored'] for r in cases),
                    both_classes=all(not r['FullFine']['zero']['collapsed'] for r in cases),
                    placement=drift['estimate'] is not None and drift['estimate']<=0)
    signs=[]
    for contrast in ['FullFine-FullCoarse','FullFine-V','FullCoarse-V']:
        a,b=[x['results']['overall']['contrasts'][contrast]['joint']['estimate'] for x in (one,two)]
        signs.append(a is not None and b is not None and np.sign(a)==np.sign(b))
    directions=all(signs)
    a,b=trial(one),trial(two)
    return dict(first=a,second=b,directions=directions,
                follow_up=all(a.values()) and all(b.values()) and directions,
                external_validation=False,replace_application=False)


def replay(root,repeat):
    out,_=lock.destinations(root,repeat)
    frozen,proof,rows,x,raw=lock.verify(root,repeat)
    cases=arrange(rows,raw['scores'],frozen['calibrations'])
    estimates=measure(cases)
    if not repeat:
        source=root/lock.vtrain.FOLDER/'results'/'clinical.json'
        check_previous(estimates,read(source)['results'])
    info=read(root/lock.inputs.FOLDER/'index.json')['records']
    model={g:{k:lock.members(out,proof,int(excluded(g)),k) for k in lock.cells.ARMS}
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
            item=probe.probe(folder,i,model[g],info[i],x[i],v['V'],raw['local'][i][key],v)
        else:
            item=None
        items.append(item)
        if (i+1)%20==0:
            print('L11 · bilateral contributions and placement',i+1,'of',len(rows),flush=True)
    count=sum(r is not None for r in items)
    names={f'{i:03}' for i,item in enumerate(items) if item is not None}
    require(all({v.stem for v in folder.glob('*'+ext)}==names for ext in ('.npz','.json')),
            'Unaccounted local field receipts')
    returns=stability(cases,items)
    return dict(results=estimates,placement=returns,fields=count,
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
    print('L11 · completed both repetitions, paired placement checks and all comparisons.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    main(cli.parse_args().root)
