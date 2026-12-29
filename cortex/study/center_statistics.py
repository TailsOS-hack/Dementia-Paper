"""WHV-L1. Paired estimates with fixed thresholds and source-specific failures.

Only vectorized scores on development people enter. No network or fitting API.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit

from cortex.study import statistics as stats
from cortex.study.prepare import require


CUTOFFS=('threshold','balanced','zero')
PAIRINGS=(('B','A'),('E','B'),('V','E'),('V','R'),('V','J'),('E','R'),
          ('V','Q'),('V','M'),('V','T'),('V','T_all'),('E','P1'),('V','P1'))
REPS=10_000


def counts(y,seed,reps=REPS):
    """First row describes the observed people. Draws are shared by every model."""
    y=stats.labels(y)
    require(set(y)=={0,1} and len(y)<30000 and type(reps)==int and 1<=reps<=100_000,
            'Invalid center resampling request')
    rng=np.random.Generator(np.random.PCG64(seed))
    w=np.ones((reps+1,len(y)),dtype=np.int16)
    for value in (0,1):
        idx=np.flatnonzero(y==value)
        w[1:,idx]=rng.multinomial(len(idx),np.ones(len(idx))/len(idx),size=reps)
        require(np.all(w[:,idx].sum(1)==len(idx)),'Incorrect bootstrap stratum')
    return w


def summary(a):
    values=np.asarray(a,'d')
    require(values.ndim==1 and len(values)>1 and not np.isinf(values).any(),'Incorrect bootstrap data')
    p=float(values[0]) if np.isfinite(values[0]) else None
    boot=values[1:][np.isfinite(values[1:])]
    return dict(estimate=p,ci=np.quantile(boot,[.025,.975]).tolist() if p is not None and len(boot)>1 else None,
                valid=int(len(boot)),total=len(values)-1,
                constant=bool(len(boot)>0 and np.ptp(boot)<1.e-12))


def ratio(num,den):
    return np.divide(num,den,out=np.full_like(num,np.nan,dtype='d'),where=den>0)


def weighted(rows,mask):
    return np.einsum('ij,j->i',rows,np.asarray(mask,dtype='d'),optimize=False)


def pair_ranks(y,raw,age,draws,tolerance=None):
    """AUROC and restricted within-center comparisons without counting pairs as people."""
    y=stats.labels(y)
    raw,age=np.asarray(raw,'d'),np.asarray(age,'d')
    require(y.shape==raw.shape==age.shape and np.isfinite(age).all() and not np.isinf(raw).any()
            and draws.ndim==2 and draws.shape[1]==len(y) and np.all(draws[0]==1)
            and (tolerance is None or tolerance>=0),'Wrong ranking inputs')
    positive=(y==1)&np.isfinite(raw)
    negative=(y==0)&np.isfinite(raw)
    u=raw[positive,None]-raw[None,negative]
    p=.5*(1.+np.sign(u))
    match=np.ones_like(u,dtype=bool)
    if tolerance is not None:
        match=np.abs(age[positive,None]-age[None,negative])<=tolerance
    a=np.ascontiguousarray(draws[:,positive],dtype='d')
    b=np.ascontiguousarray(draws[:,negative],dtype='d')

    def average(kernel):
        # The products weight each pair by both people's multiplicities.
        # Small exact count and half-count products, no BLAS dispatch.
        product=np.einsum('ij,jk->ik',a,kernel,optimize=False)
        return np.einsum('ij,ij->i',product,b,optimize=False)

    points=average(p*match)
    denom=average(match.astype('d'))
    meta=dict(pairs=int(match.sum()),ties=int((match&(u==0)).sum()),
              ad_with_partner=int(match.any(1).sum()),cn_with_partner=int(match.any(0).sum()))
    return ratio(points,denom),meta


def probabilities(record):
    z=np.asarray(record['raw'],dtype='d')
    p=np.asarray(record['p'],dtype='d')
    require(z.ndim==1 and z.shape==p.shape and not np.isinf(z).any() and not np.isinf(p).any()
            and np.all(~np.isfinite(p)|np.isfinite(z)) and
            np.all((p[np.isfinite(p)]>=0)&(p[np.isfinite(p)]<=1)),'Invalid score record')
    return z,p


def decision(record,key):
    require(key in CUTOFFS,'Invalid operating rule')
    z,p=probabilities(record)
    if key=='zero':
        return expit(z),.5
    t=record[key]
    require(t is None or (np.isfinite(t) and 0<=t<=1),'Invalid operating point')
    return p,t


def score_details(y,record):
    """Describe scores even if the high-sensitivity decision is unavailable."""
    z,p=probabilities(record)
    yr=stats.labels(y)
    have=np.isfinite(z)
    ok=np.isfinite(p)
    yrank,raw=yr[have],z[have]
    yscore,valid=yr[ok],p[ok]
    base=dict(average_precision=stats.average_precision(yrank,raw),
              raw_unique=int(np.unique(raw).size),probability_unique=int(np.unique(valid).size),
              accepted_ad=int(yscore.sum()),accepted_cn=len(yscore)-int(yscore.sum()),
              raw_range=None,raw_sd=None,probability_range=None,probability_sd=None,
              observed=None,mean=None,bias=None,unscaled_brier=None)
    if have.any():
        base.update(raw_range=[float(raw.min()),float(raw.max())],raw_sd=float(raw.std()),
                    unscaled_brier=float(np.mean((expit(raw)-yrank)**2)))
    if ok.any():
        base.update(probability_range=[float(valid.min()),float(valid.max())],
                    probability_sd=float(valid.std()),observed=float(yscore.mean()),
                    mean=float(valid.mean()),bias=float(np.mean(valid-yscore)))
    return base


def diagnostic_counts(summary):
    """Predictive values depend on the case fraction. Failures are never counted as calls."""
    tp,tn,fp,fn=(summary[k] for k in ('tp','tn','fp','fn'))
    require(tp+tn+fp+fn==summary['scored'],'Wrong accepted denominator')
    return dict(positive=tp+fp,negative=tn+fn,
                ppv=tp/(tp+fp) if tp+fp else None,npv=tn/(tn+fn) if tn+fn else None)


def measures(y,record,draws,key):
    p,threshold=decision(record,key)
    empty=np.full(len(draws),np.nan)
    fields=('sensitivity','specificity','balanced_accuracy','accepted_balanced_accuracy',
            'call_fraction','accuracy')
    if threshold is None:
        return {s:empty.copy() for s in fields},None
    valid=np.isfinite(p)
    hit=valid&((p>=threshold)==y)
    ad=(y==1)
    cn=(y==0)
    tp,tn=weighted(draws,hit&ad),weighted(draws,hit&cn)
    total_pos,total_neg=weighted(draws,ad),weighted(draws,cn)
    pa,pb=weighted(draws,valid&ad),weighted(draws,valid&cn)
    true_pos,true_neg=ratio(tp,total_pos),ratio(tn,total_neg)
    points={'sensitivity':true_pos,'specificity':true_neg,'balanced_accuracy':.5*(true_pos+true_neg),
            'accepted_balanced_accuracy':.5*(ratio(tp,pa)+ratio(tn,pb)),
            'accuracy':ratio(tp+tn,total_pos+total_neg),
            'call_fraction':ratio(weighted(draws,p>=threshold),pa+pb)}
    detail=stats.evaluate(y,p,threshold)
    for label in fields[:-2]:
        if detail[label] is not None:
            require(abs(points[label][0]-detail[label])<1.e-12,'Failure denominators disagree')
    detail.update(diagnostic_counts(detail))
    detail['collapsed']=bool(np.unique(p[valid]>=threshold).size<2)
    return points,detail


def assess(y,age,record,draws):
    """Higher raw values always favor AD. Ranking uses unrounded logits."""
    y=stats.labels(y)
    z,p=probabilities(record)
    require(len(z)==len(y) and set(y)=={0,1},'Missing label or participant')
    valid=np.isfinite(p)
    have_z=np.isfinite(z)
    auc,all_meta=pair_ranks(y,z,age,draws)
    rank3,meta=pair_ranks(y,z,age,draws,3.)
    if np.isfinite(auc[0]):
        require(abs(auc[0]-stats.auc(y[have_z],z[have_z]))<1.e-12,'Rank calculation disagrees')
    output={'auroc':auc,'age_rank':rank3,'coverage':weighted(draws,have_z)/len(y),
            'calibrated_coverage':weighted(draws,valid)/len(y),
            'brier':ratio(weighted(draws,np.where(valid,(p-y)**2,0.)),weighted(draws,valid))}
    detail={'scores':score_details(y,record),'all_pairs':all_meta,'matched':meta,'raw_scored':int(have_z.sum()),
            'calibrated':int(valid.sum()),'n':len(y)}
    for key in CUTOFFS:
        measures_by_draw,detail[key]=measures(y,record,draws,key)
        prefix='' if key=='threshold' else key+'_rule_'
        output.update({prefix+k:v for k,v in measures_by_draw.items()})
    return output,detail


def summarize(matrix,comparisons=PAIRINGS):
    names=list(matrix)
    require(names and all(set(matrix[name])==set(matrix[names[0]]) for name in names),
            'Unmatched model summaries')
    table={name:{key:summary(v) for key,v in entry.items()} for name,entry in matrix.items()}
    diffs={}
    for a,b in comparisons:
        if a in matrix and b in matrix:
            diffs[f'{a}-{b}']={metric:summary(values-matrix[b][metric])
                              for metric,values in matrix[a].items()}
    return dict(models=table,contrasts=diffs)


def average(by_group,groups):
    require(len(groups)>=1 and len(groups)==len(set(groups)) and set(groups)<=set(by_group),
            'Wrong center aggregation')
    common=set.intersection(*(set(by_group[k]) for k in groups))
    matrix={}
    for name in sorted(common):
        keys=by_group[groups[0]][name]
        # Missing values deliberately propagate, so a center cannot drop out invisibly.
        matrix[name]={key:np.mean([by_group[g][name][key] for g in groups],axis=0)
                      for key in keys}
    return matrix


def compare(cases,groups,reps=REPS):
    require(len(groups)==3 and set(cases)==set(groups),'Missing center')
    by_group={}
    tables={}
    for j,group in enumerate(groups):
        people=cases[group]
        y=stats.labels(people['y'])
        age=np.asarray(people['age'],float)
        draws=counts(y,85791+j,reps)
        values={}
        details={}
        for kind,record in people['models'].items():
            require(kind!='P1' or group!='Besga','No P1 training assessment')
            values[kind],details[kind]=assess(y,age,record,draws)
        by_group[group]=values
        tables[group]=dict(**summarize(values),detail=details,
                           people=len(y),ad=int(y.sum()),cn=int(len(y)-y.sum()))
    tables['overall']=summarize(average(by_group,groups))
    tables['brainlat']=summarize(average(by_group,[c for c in groups if c!='Besga']))
    return tables


def priority(tables,groups):
    comparisons=tables['overall']['contrasts']
    improvement=[]
    for ref in ('E','R'):
        item=comparisons['V-'+ref]['balanced_accuracy']
        improvement.append(item['ci'] is not None and item['ci'][0]>0 and item['valid']==item['total'])
    varied=covered=strong=True
    for group in groups:
        d=tables[group]['detail']
        v=d['V']['threshold']
        covered &= all(d['V']['raw_scored']>=d[k]['raw_scored'] for k in ('E','R'))
        varied &= v is not None and not v['collapsed']
        strong &= v is not None and all(v[k]>=.85 and v[k+'_ci'][0]>=.80
                                       for k in ('sensitivity','specificity'))
    return dict(improves_E=improvement[0],improves_R=improvement[1],no_collapse=varied,
                no_coverage_loss=covered,priority=all(improvement) and varied and covered,
                class_targets=strong,external_validation=False)
