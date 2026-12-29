"""Proposed external-study descriptive metrics. No patient I/O or release path.

The rehearsal uses invented records. These routines do not change or replace the
existing paired endpoint and cannot qualify a study or approve an application.
"""
from __future__ import annotations
from collections import Counter
import math
import numpy as np
from scipy.optimize import brentq,minimize
from scipy.special import expit,logit

from research.dementia_round3 import statistics as paired


def require(value,message):
    if not value:
        raise ValueError(message)


def valid_score(p):
    return (isinstance(p,(float,int,np.floating,np.integer)) and
            not isinstance(p,(bool,np.bool_)) and 0<=p<=1 and math.isfinite(p))


def fraction(h,n):
    """Show the denominator explicitly, including unestimable strata."""
    require(all(isinstance(z,(int,np.integer)) and not isinstance(z,(bool,np.bool_)) and z>=0
                for z in (h,n)) and h<=n,'Invalid integer denominator or count')
    h,n=int(h),int(n)
    return dict(count=h,n=n,estimate=h/n if n else None,exact95=paired.exact_interval(h,n))


def inputs(y,p):
    labels,scores=list(y),list(p)
    require(len(labels)==len(scores) and all(type(x) is int and x in (0,1) for x in labels)
            and all(valid_score(x) for x in scores),'Expected paired, finite accepted scores')
    return np.asarray(labels,dtype=int),np.asarray(scores,dtype='d')


def ranks(y,p):
    """Midrank ROC area and noninterpolated average precision, one step per tie."""
    y,p=inputs(y,p)
    positives=int(y.sum())
    negatives=len(y)-positives
    if not positives or not negatives:
        return dict(auroc=None,average_precision=None,distinct=len(np.unique(p)))
    levels,index=np.unique(p,return_inverse=True)
    count=np.bincount(index)
    hits=np.bincount(index,weights=y).astype(np.int64)
    controls=count-hits
    twice=np.dot(2*np.cumsum(controls)-controls,hits)
    precision=np.cumsum(hits[::-1])/np.cumsum(count[::-1])
    return dict(auroc=float(twice)/(2*positives*negatives),
                average_precision=float(np.dot(precision,hits[::-1]))/positives,
                distinct=len(levels))


def calibration(y,p):
    """Evaluate score calibration without updating a prediction.

    Report an offset at unit slope and the free intercept and slope separately.
    Clip only in log odds. Never fit free coefficients to one class, a constant,
    or a completely or quasi separated set of scores.
    """
    y,p=inputs(y,p)
    out=dict(n=len(y),offset=None,intercept=None,slope=None,reason=None,
             brier=None,observed_minus_mean=None,bands=[],clip=1e-6)
    if not len(y):
        out['reason']='no_accepted_scores'
        return out
    out.update(brier=float(np.mean((y-p)**2)),observed_minus_mean=float(np.mean(y-p)))
    which=np.searchsorted([.2,.4,.6,.8],p,side='right')
    for j in range(5):
        sub=which==j
        out['bands'].append(dict(lower=j/5,upper=(j+1)/5,include_upper=j==4,
                                 mean=float(p[sub].mean()) if sub.any() else None,
                                 observed=fraction(y[sub].sum(),sub.sum())))
    if len(set(y))!=2:
        out['reason']='one_class'
        return out
    x=logit(p.clip(out['clip'],1-out['clip']))
    out['offset']=float(brentq(lambda a: float(np.sum(expit(a+x)-y)),-60.,60.))
    if np.ptp(x)<1e-10:
        out['reason']='constant'
        return out
    if x[y==1].min()>=x[y==0].max() or x[y==0].min()>=x[y==1].max():
        out['reason']='separation'
        return out
    design=np.column_stack([np.ones(len(y)),x])
    def objective(theta):
        u=design@theta
        return float(np.mean(np.logaddexp(0.,u)-u*y)),design.T@(expit(u)-y)/len(y)
    result=minimize(objective,[0.,1.],jac=True,method='BFGS',options=dict(gtol=1e-9,maxiter=1000))
    a,b=result.x
    prob=expit(design@result.x)
    curvature=design.T@((prob*(1-prob))[:,None]*design)/len(y)
    if (not np.isfinite(result.x).all() or np.abs(objective(result.x)[1]).max()>1e-6
            or not np.isfinite(curvature).all() or np.linalg.eigvalsh(curvature).min()<=1e-10):
        out['reason']='unidentified_fit'
        return out
    out.update(intercept=float(a),slope=float(b))
    return out


def counts(rows,model,t):
    """All eligible binary decisions, with separate failures and abstentions."""
    require(valid_score(t) and model in ('old','new'),'Unknown cutoff or arm')
    require(all(type(r['diagnosis']) is int and r['diagnosis'] in (0,1)
                and r.get('group',('CN','AD')[r['diagnosis']])==('CN','AD')[r['diagnosis']]
                for r in rows),'Unknown binary reference')
    groups={}
    for code,name in [(0,'CN'),(1,'AD')]:
        subset=[r for r in rows if r['diagnosis']==code]
        yes=no=0
        outcomes=Counter()
        for row in subset:
            status,p=row[model+'_status'],row[model+'_score']
            if status=='ok':
                require(valid_score(p),'Unusable accepted score')
                yes+=int(p>=t)
                no+=int(p<t)
            else:
                require(status in ('abstain','failed') and p is None,'Unusable failure record')
            outcomes[status]+=1
        n=len(subset)
        require(no+yes==outcomes['ok'] and sum(outcomes.values())==n,'Unreconciled clinical flow')
        groups[name]=dict(predicted_ad=yes,predicted_cn=no,failed=outcomes['failed'],
                          abstained=outcomes['abstain'],coverage=fraction(no+yes,n),
                          correct=fraction(yes if code else no,n),
                          accepted_correct=fraction(yes if code else no,no+yes))
    require(sum(s['coverage']['n'] for s in groups.values())==len(rows),'Unexpected binary endpoint')
    return groups


def describe(rows,model,t):
    """Confusion and coverage for everyone. Scores describe accepted cases only."""
    confusion=counts(rows,model,t)
    accepted=[r for r in rows if r[model+'_status']=='ok']
    y=[r['diagnosis'] for r in accepted]
    p=[r[model+'_score'] for r in accepted]
    return dict(confusion=confusion,coverage=fraction(len(y),len(rows)),
                accepted={**ranks(y,p),'calibration':calibration(y,p)})


def distribution(a):
    require(all(math.isfinite(x) for x in a),'Nonfinite summary')
    return dict(n=len(a),quartiles=np.quantile(a,[.25,.5,.75]).tolist() if a else None)


def mci(rows,thresholds):
    """Score and fixed-AD attribution summaries only, with no binary MCI label."""
    require(set(thresholds)=={'old','new'} and all(valid_score(t) for t in thresholds.values()),
            'Invalid locked thresholds')
    result=dict(n=len(rows),models={})
    require(all(r['group']=='MCI' and 'diagnosis' not in r for r in rows),'Unexpected MCI endpoint')
    for arm,t in thresholds.items():
        status=Counter(r[arm+'_status'] for r in rows)
        require(set(status)<={'ok','abstain','failed'},'Missing MCI status')
        values=[]
        maps=[]
        for r in rows:
            p,q=r[arm+'_score'],r[arm+'_ad_share']
            if r[arm+'_status']=='ok':
                require(valid_score(p) and (q is None or valid_score(q)),'Invalid MCI record')
                values.append(p)
                if q is not None:maps.append(q)
            else:
                require(p is None and q is None,'Unsupported MCI record')
        result['models'][arm]=dict(scored=distribution(values),ad_map_share=distribution(maps),
                    missing_maps=len(values)-len(maps),coverage=fraction(len(values),len(rows)),
                    failed=status['failed'],abstained=status['abstain'],
                    above_among_scored=fraction(sum(p>=t for p in values),len(values)))
    result['paired_new_minus_old']=distribution([r['new_score']-r['old_score'] for r in rows
                                               if r['old_status']==r['new_status']=='ok'])
    return result
