"""WHV-L7. Independent arithmetic after sealing the combined-model report."""
from __future__ import annotations
import argparse
import math
import os
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest
import torch

from cortex.study import combined_report as study,combined_training as train,center_capture
from cortex.study.overlap import read
from cortex.study.prepare import require,digest

MEMBERS=('B','E','V','J','Pair')
BLENDS=('Equal','Average','Guarded')
NAMES=MEMBERS+BLENDS
CENTERS=('Besga','COB','CLB')
CONTRASTS=[('Guarded',b) for b in NAMES[:-1]]+[('Average','Equal')]


def same(x,y):
    if isinstance(y,dict):
        require(isinstance(x,dict) and x.keys()==y.keys(),'Different output fields')
        for k in y:
            same(x[k],y[k])
    elif isinstance(y,list):
        require(isinstance(x,list) and len(x)==len(y),'Different number of measurements')
        for a,b in zip(x,y,strict=True):
            same(a,b)
    elif y is None or type(y) in (bool,int):
        require(x is y or (type(x)==type(y) and x==y),'Different flag or count')
    else:
        require(type(x) in (int,float) and math.isfinite(x) and
                math.isclose(float(x),float(y),rel_tol=0.,abs_tol=1.e-12),'Different estimate')


def interval(series,unit=1):
    """Linear interpolation of sorted finite replicates, excluding the first."""
    z=np.asarray(series,'d')/unit
    require(z.ndim==1 and not np.any(np.isinf(z)),'Invalid measurement')
    good=np.sort(z[1:][np.isfinite(z[1:])])
    answer=None if np.isnan(z[0]) else float(z[0])
    limits=None
    if len(good)>1 and answer is not None:
        limits=[]
        for fraction in (.025,.975):
            q=fraction*(len(good)-1)
            i=int(q)
            limits.append(float(good[i]+(good[i+1]-good[i])*(q-i)))
    return dict(estimate=answer,ci=limits,total=len(z)-1,valid=len(good),
                constant=bool(len(good)>0 and good[-1]-good[0]<1.e-12))


def confirm_table(given,series,unit=1):
    if not series:
        same(given,None)
        return
    expected={name:{k:interval(a,unit) for k,a in row.items()} for name,row in series.items()}
    delta={a+'-'+b:{k:interval(row-series[b][k],unit) for k,row in series[a].items()}
           for a,b in CONTRASTS if a in series and b in series}
    same(given,dict(models=expected,contrasts=delta))


def sample(y,index,reps):
    """Construct lists of sampled people for the two diagnostic strata."""
    stream=np.random.default_rng((72501,72502,72503)[index])
    by_label=[]
    for label in [0,1]:
        which=np.where(y==label)[0]
        n=len(which)
        weights=stream.multinomial(n,[1./n]*n,size=reps)
        ids=np.repeat(np.tile(which,reps),weights.ravel()).reshape(reps,n)
        by_label.append(np.vstack((which,ids)))
    return by_label


def ranks(values,draws):
    """Count strict wins and half ties by searching ordered control scores."""
    points=[]
    for start in range(0,len(draws[0]),512):
        zeros,ones=[values[v[start:start+512]] for v in draws]
        # Every finite score lies in one row-specific interval in [0, rows).
        available=np.unique(values[np.isfinite(values)])
        base=len(available)+1
        offset=np.arange(len(zeros))[:,None]*base
        control=np.searchsorted(available,zeros)+offset
        positive=np.searchsorted(available,ones)+offset
        ordered=np.sort(control,axis=1).ravel()
        left=np.searchsorted(ordered,positive,side='left')-np.arange(len(zeros))[:,None]*zeros.shape[1]
        right=np.searchsorted(ordered,positive,side='right')-np.arange(len(zeros))[:,None]*zeros.shape[1]
        n=np.isfinite(zeros).sum(1)*np.isfinite(ones).sum(1)
        wins=np.where(np.isfinite(ones),left+right,0).sum(1)
        require(np.all((wins>=0)&(wins<=2*n)),'Invalid tie handling')
        points.append(np.divide(wins,2*n,out=np.full(len(n),np.nan),where=n>0))
    return np.hstack(points)


def scores(y,z,p,draws):
    ids=np.column_stack(draws)
    valid=np.isfinite(p[ids]).sum(1)
    loss=np.nansum((p[ids]-y[ids])**2,axis=1)
    return dict(auroc=ranks(z,draws),coverage=np.isfinite(z[ids]).mean(1),
                brier=np.divide(loss,valid,out=np.full(len(ids),np.nan),where=valid>0))


def rates(y,z,threshold,draws,unit):
    if threshold is None:
        return None,None
    cn,ad=draws
    tn=(z[cn]<threshold).sum(1)*(unit//cn.shape[1])
    tp=(z[ad]>=threshold).sum(1)*(unit//ad.shape[1])
    require(np.all((tn+tp)%2==0),'Bad scale')
    vector=dict(sensitivity=tp,specificity=tn,balanced_accuracy=(tn+tp)//2,
                least_class=np.minimum(tp,tn))
    counts={}
    high=z>=threshold
    valid=np.isfinite(z)
    for lab,cls,metric in ((0,'cn','specificity'),(1,'ad','sensitivity')):
        mask=y==lab
        n=int(mask.sum())
        n0=int((mask&(z<threshold)).sum())
        n1=int((mask&high).sum())
        correct=n1 if lab else n0
        counts[cls]=n
        counts[cls+'_failures']=n-n1-n0
        counts['tp' if lab else 'fp']=n1
        counts['fn' if lab else 'tn']=n0
        counts[metric]=correct/n
        ci=binomtest(correct,n).proportion_ci(method='exact')
        counts[metric+'_ci']=[float(ci.low),float(ci.high)]
    counts.update(n=len(y),scored=int(valid.sum()),cutoff=float(threshold),
                  coverage=float(valid.mean()),collapsed=len(set(high[valid]))<2,
                  balanced_accuracy=(counts['sensitivity']+counts['specificity'])/2,
                  least_class=min(counts['sensitivity'],counts['specificity']))
    return counts,vector


def contributions(y,z,params,values):
    active=np.isfinite(z)
    xx=values[active]
    coef=np.array(params['weights'])
    terms=coef*(4*expit(xx)-2)
    reconstructed=params['intercept']+np.dot(terms,np.ones(5))
    require(np.allclose(reconstructed,z[active],atol=1.e-13,rtol=0.),'Score reconstruction failed')
    result={}
    for j,member in enumerate(MEMBERS):
        old=z[active]>=0
        new=reconstructed-terms[:,j]
        # The equivalent sigmoid identity can round a theoretical zero differently.
        near=np.flatnonzero(np.abs(new)<1.e-13)
        for i in near:
            v=coef*(2*np.tanh(xx[i]/2))
            v[j]=0.
            new[i]=params['intercept']+v.sum()
        changed=(new>=0)
        gain={}
        for k,label in enumerate(('specificity','sensitivity')):
            selected=y[active]==k
            a=int(np.count_nonzero(changed[selected]==k))
            b=int(np.count_nonzero(old[selected]==k))
            gain[label+'_change']=(a-b)/int((y==k).sum())
        result[member]=dict(n=len(xx),mean=float(terms[:,j].mean()),
            absolute=float(np.abs(terms[:,j]).mean()),switched=int((old!=changed).sum()),
            up=int((~old&changed).sum()),down=int((old&~changed).sum()),**gain)
    return result


def verify(cases,recipes,report,reps):
    """Rebuild the estimates from sampled person lists, including failed scans."""
    require(set(cases)==set(CENTERS)==set(report['groups']) and
            report['paired_draws']==reps and set(recipes)=={'3','5','6','7'},'Incomplete comparisons')
    unit=2*math.lcm(*(int((cases[k]['y']==v).sum()) for k in CENTERS for v in (0,1)))
    require(0<unit<2**48,'Invalid rate precision')
    vectors={key:[] for key in ('raw','threshold')}
    continuous=[]
    varied=equivalent=True
    for i,g in enumerate(CENTERS):
        group=cases[g]
        y=group['y']
        draws=sample(y,i,reps)
        item=report['groups'][g]
        require(set(item['detail'])==set(group['models'])==set(NAMES) and
                set(item['components'])==set(BLENDS),'Missing method or contribution')
        inputs=np.column_stack([group['models'][name]['raw'] for name in MEMBERS])
        source=recipes[('6','5','3')[i]]['models']
        methods={key:{} for key in vectors}
        ranks_by_arm={}
        for name in NAMES:
            detail=item['detail'][name]
            record=group['models'][name]
            z,p=record['raw'],record['p']
            if name in BLENDS:
                same(item['components'][name],contributions(y,z,source[name]['fit'],inputs))
            reference=group['models']['Guarded']['raw']
            equivalent&=bool(np.array_equal(np.isfinite(z),np.isfinite(reference)))
            ranks_by_arm[name]=scores(y,z,p,draws)
            same(detail['calibrated'],int(np.isfinite(p).sum()))
            same(detail['raw_rank'],float(ranks_by_arm[name]['auroc'][0]))
            same(detail['scores']['raw_sd'],float(np.nanstd(z)))
            same(detail['scores']['raw_range'],[float(np.nanmin(z)),float(np.nanmax(z))])
            same(detail['rounding_crossings'],int(np.count_nonzero((z>=0.)!=(expit(z)>=.5))))
            for key,values,t in (('raw',z,0.),('threshold',p,record['threshold'])):
                counts,rows=rates(y,values,t,draws,unit)
                same(detail[key],counts)
                if counts is not None:
                    methods[key][name]=rows
                    if name=='Guarded' and key=='raw':
                        varied&=not counts['collapsed']
        continuous.append(ranks_by_arm)
        confirm_table(item['scores'],ranks_by_arm)
        for key in methods:
            confirm_table(item['policies'][key],methods[key],unit)
            vectors[key].append(methods[key])
    score_average={a:{field:sum(v[a][field] for v in continuous)/3
                      for field in continuous[0][a]} for a in NAMES}
    confirm_table(report['continuous'],score_average)
    for key in vectors:
        first,second,third=vectors[key]
        shared=first.keys()&second.keys()&third.keys()
        estimates={}
        for name in shared:
            a,b,c=[r[name]['balanced_accuracy'] for r in (first,second,third)]
            worst=np.minimum(np.minimum(a,b),c)
            classes=[v[name][k] for v in (first,second,third) for k in ('specificity','sensitivity')]
            estimates[name]=dict(lowest_group=3*worst,mean_group=a+b+c,
                                 lowest_class=3*np.minimum.reduce(classes))
        confirm_table(report['overall'][key],estimates,3*unit)
        if key=='raw':
            main=estimates['Guarded']
            contrast=interval(main['lowest_group']-estimates['Equal']['lowest_group'],3*unit)
            same(report['primary'],contrast)
            rules=dict(no_collapse=varied,coverage=equivalent,
                       lower_positive=bool(contrast['ci'] and contrast['ci'][0]>0),
                       weakest_class_at_least_all=all(main['lowest_class'][0]>=r['lowest_class'][0]
                                                     for r in estimates.values()),
                       mean_at_least_all=all(main['mean_group'][0]>=r['mean_group'][0]
                                              for r in estimates.values()))
            same(report['criterion'],rules)
    return all(rules.values())


def run(root):
    torch.set_num_threads(2)
    folder=root/train.FOLDER
    summary=folder/'summary.json'
    require(summary.is_file() and not summary.is_symlink(),'Unrecognized report')
    original=digest(summary)
    document,rows,runs,profile=train.confirm(root)
    doc=read(summary)
    reps=10000
    require(doc['method']==dict(lock=digest(folder/'lock.json'),reps=reps,
            code=digest(Path(study.__file__)),stats=digest(Path(study.stats.__file__)),
            metrics=digest(Path(study.rates.__file__))) and
            doc['repeat_equal'] is (doc['repeat'] is None),'Wrong model or summary')
    decisions=[]
    for k in train.RUNS:
        recipes=document['training'][k]
        cases=study.assemble(rows,runs[k],profile,recipes)
        target=doc['repeat'] if k=='repetition' and doc['repeat'] is not None else doc['summary']
        decisions.append(verify(cases,recipes,target,reps))
    require(doc['priority'] is all(decisions) and original==digest(summary)
            and document['method']==train.signature(root),'Decision mismatch or changed report')
    center_capture.store(folder/'audit.json',dict(summary=original,code=digest(Path(__file__)),
        repetitions=2,arms=8,comparisons=8,draws=reps,people=len(rows),priority=all(decisions)))
    print('Checked L7 groups, rules, contrasts, ablations and priorities on both repetitions.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    os.umask(0o077)
    run(parser.parse_args().root)
