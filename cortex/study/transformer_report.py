"""WHV-T2. Paired contrasts with source, common-denominator and calibration checks."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from cortex.study import (center_report as original,center_statistics as metrics,
                          center_lock as baseline,center_train as training,
                          transformer_input as data,transformer_head as head,
                          transformer_fit as fit,center_sampling as groups,center_capture as native)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


REFERENCE=('V','E','R','J')
METHODS=(*head.ARMS,*REFERENCE)
COMPARISONS=(('Stable','V'),('Stable','Joint'),('Stable','Terms'),('Mean','First'),
             ('Mean','Random'),('Joint','Terms'),('Stable','E'),('Stable','R'),
             ('Terms','J'),('First','Random'))
CENTERS=tuple(groups.GROUPS)


def assemble(records,features,locked,prior):
    raw=fit.predict(records,features,locked['models'])
    require(raw==locked['raw'] and fit.calibrations(records,raw)==locked['calibrations'],
            'Sealed omitted scores or cutoffs changed')
    cases={}
    for group in CENTERS:
        key=str(groups.ALL^groups.group_key(group))
        ids=[i for i,r in enumerate(records) if r['origin']['center']==group]
        source=prior[group]
        require(ids==source['ids'] and
                np.array_equal(source['y'],[records[i]['origin']['y'] for i in ids]) and
                np.array_equal(source['age'],[records[i]['origin']['age'] for i in ids]) and
                not set(ids)&set(i for i,m in locked['calibrations'][key]['source']),
                'L1 group, label, age or exclusion mismatch')
        methods={n:source['models'][n] for n in REFERENCE}
        for arm in head.ARMS:
            table=locked['calibrations'][key]['models'][arm]
            values=[raw[i][key].get(arm) for i in ids]
            item=original.decode(values,table)
            expected=np.array([records[i]['accepted'] for i in ids])
            require(np.array_equal(np.isfinite(item['raw']),expected) and
                    np.array_equal(np.isfinite(item['p']),expected&(table['slope'] is not None)),
                    'Transformer coverage mismatch')
            methods[arm]=item
        require(all(np.all(~np.isfinite(methods['Stable']['raw'])|np.isfinite(methods[n]['raw']))
                    for n in REFERENCE),'Unsupported additional acquisition')
        cases[group]=dict(ids=ids,y=source['y'],age=source['age'],models=methods)
    return cases


def point_check(y,entry,detail,observed):
    """Direct pairs and counts at each decision policy, including rejected cases."""
    raw,prob=metrics.probabilities(entry)
    positive=raw[(y==1)&np.isfinite(raw)]
    negative=raw[(y==0)&np.isfinite(raw)]
    n=len(positive)*len(negative)
    if n:
        larger=sum(int((negative<a).sum()) for a in positive)
        ties=sum(int((negative==a).sum()) for a in positive)
        require(abs((2*larger+ties)/(2*n)-observed['auroc'][0])<1.e-12,
                'Raw ranking difference')
    else:
        require(np.isnan(observed['auroc'][0]),'Ranking without both classes')
    for key in metrics.CUTOFFS:
        value,cutoff=metrics.decision(entry,key)
        prefix='' if key=='threshold' else key+'_rule_'
        if cutoff is None:
            require(detail[key] is None and np.isnan(observed[prefix+'balanced_accuracy']).all(),
                    'Improper decision on unavailable cutoff')
            continue
        hits=[sum(bool(np.isfinite(p) and (p>=cutoff)==c) for p in value[y==c]) for c in (0,1)]
        expected=sum(a/int((y==c).sum()) for c,a in enumerate(hits))/2
        require(hits==[detail[key]['tn'],detail[key]['tp']] and
                abs(expected-observed[prefix+'balanced_accuracy'][0])<1.e-12,'Denominator discrepancy')


def compare(cases,reps=metrics.REPS):
    require(tuple(sorted(cases))==tuple(sorted(CENTERS)),'Missing contributing center')
    tables={}
    by_group={}
    for j,group in enumerate(CENTERS):
        data_group=cases[group]
        y,age=data_group['y'],data_group['age']
        require(set(data_group['models'])==set(METHODS) and
                len(set(data_group['ids']))==len(y)==len(age),'Mismatched comparison')
        draws=metrics.counts(y,85791+j,reps)
        values,details={},{}
        for name in METHODS:
            entry=data_group['models'][name]
            values[name],details[name]=metrics.assess(y,age,entry,draws)
            point_check(y,entry,details[name],values[name])
        by_group[group]=values
        tables[group]=dict(**metrics.summarize(values,COMPARISONS),detail=details,
                           people=len(y),ad=int(y.sum()),cn=int(len(y)-y.sum()))
    for title,centers in (('overall',CENTERS),('brainlat',CENTERS[1:])):
        tables[title]=metrics.summarize(metrics.average(by_group,centers),COMPARISONS)
    return tables


def subset(cases,mode):
    require(mode in ('age','common','calibrated'),'Unknown sensitivity analysis')
    result={}
    for group,data_group in cases.items():
        mask=np.ones(len(data_group['y']),bool)
        if mode=='age':
            mask=(data_group['age']>=60)&(data_group['age']<=85)
        else:
            for v in data_group['models'].values():
                mask&=np.isfinite(v['raw' if mode=='common' else 'p'])
        sample=original.subset(data_group,mask)
        if set(sample['y'])!={0,1}:
            return None
        result[group]=sample
    return result


def criteria(tables):
    focal=tables['overall']['contrasts']

    def clears(name):
        info=focal['Stable-'+name]['balanced_accuracy']
        return info['ci'] is not None and info['ci'][0]>0 and info['valid']==info['total']

    diverse=covered=strong=True
    for group in CENTERS:
        section=tables[group]['detail']
        stable=section['Stable']
        item=stable['threshold']
        covered &= all(stable[k]>=section['V'][k] for k in ('raw_scored','calibrated'))
        diverse &= item is not None and not item['collapsed']
        strong &= item is not None and all(item[k]>=.85 and item[k+'_ci'][0]>=.80
                                           for k in ('sensitivity','specificity'))
    return dict(improves_V=clears('V'),improves_Terms=clears('Terms'),no_collapse=diverse,
                coverage=covered,priority=clears('V') and clears('Terms') and diverse and covered,
                clinical_targets=strong,external_validation=False)


def summarize(cases,reps=None):
    if reps is None:
        reps=metrics.REPS
    main=compare(cases,reps)
    output=dict(results=main,criteria=criteria(main))
    for name in ('age','common','calibrated'):
        small=subset(cases,name)
        if small is None:
            output[name]=None
        elif all(cases[g]['ids']==small[g]['ids'] for g in CENTERS):
            output[name]=main
        elif (name=='calibrated' and output['common'] is not None and
              all(output['common'][g]['people']==len(small[g]['ids']) for g in CENTERS)):
            # Every calibrated score requires an available raw score.
            output[name]=output['common']
        else:
            output[name]=compare(small,reps)
    return output


def technical(records,items):
    report={}
    require(len(items)==len(records),'Incorrect technical record')
    for group in ('pooled',*CENTERS):
        entries=[]
        for r,a in zip(records,items,strict=True):
            require(r['i']==a['i'] and r['accepted']==a['accepted'],'Lost technical exclusion')
            if group=='pooled' or r['origin']['center']==group:
                entries.append(a)
        props=[v['properties'] for v in entries if v['accepted']]
        require(props,'All projections failed')
        failed=Counter(v['stage']+'_'+v['failure'] for v in entries if not v['accepted'])
        percentiles={k:np.quantile([p[k] for p in props],[0.,.25,.5,.75,1.]).tolist()
                     for k in ('rms','expansion','angle','margin','patches','local','error')}
        axes=np.array([p['axes'] for p in props],dtype=np.int64)
        report[group]=dict(n=len(entries),included=len(props),failures=dict(failed),
                           expanded=sum(p['expansion']>1. for p in props),
                           planes=axes.sum(0).tolist(),percentiles=percentiles)
    return report


def baseline_check(results,reference):
    for group in (*CENTERS,'brainlat','overall'):
        p,q=results[group],reference[group]
        for k in REFERENCE:
            require(p['models'][k]==q['models'][k],'Reference estimate or draw changed')
            if group in CENTERS:
                require(p['detail'][k]==q['detail'][k],'Reference count changed')


def signature(root):
    return dict(protocol=digest(data.volume.PLAN),method=digest(Path(__file__)),
                inputs=digest(root/data.FOLDER/'index.json'),
                lock=digest(root/fit.FOLDER/'lock.json'),
                repeat=digest(root/fit.FOLDER/'repeated.json'),
                original=digest(root/training.FOLDER/'lock.json'),
                original_summary=digest(root/training.FOLDER/'results'/'clinical.json'),
                code={m.__name__:digest(Path(m.__file__)) for m in
                      (fit,head,data,original,baseline,training,metrics,groups)},replicates=metrics.REPS)


def run(root):
    proof=signature(root)
    folder=root/training.FOLDER
    lock,_,roster,raw=baseline.verify(root,folder)
    prior=original.assemble(roster,raw,lock['calibrations'])
    clinical=read(folder/'results'/'clinical.json')
    require(clinical['method']['lock']==proof['original'] and
            clinical['method']['repeats']==metrics.REPS,'Earlier comparison changed')
    trained=fit.confirmed(root)
    records,features=data.fetch(root)
    require(all(x['origin']==y['origin'] and (not y['accepted'] or x['accepted'])
                for x,y in zip(roster,records,strict=True)),'Population mismatch')
    items=read(root/data.FOLDER/'index.json')['fields']
    cases=assemble(records,features,trained,prior)
    summary=summarize(cases)
    baseline_check(summary['results'],clinical['results'])
    if summary['age'] is not None:
        baseline_check(summary['age'],clinical['ages60to85'])
    strata={group:original.demographics(records,cases[group]) for group in CENTERS}
    geometry=technical(records,items)
    require(signature(root)==proof and trained==fit.confirmed(root),'Data changed during analysis')
    out=root/fit.FOLDER/'results'
    private(out)
    report=dict(method=proof,flow=geometry,strata=strata,**summary)
    native.store(out/'summary.json',report)
    print('T2 verified all decision rules, center assignments and L1 references. Records',len(records))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
