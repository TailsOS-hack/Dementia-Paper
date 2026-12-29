"""WHV-L1Q. What can unobserved test scores change in an AUROC comparison?"""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np

from cortex.study import statistics
from cortex.study.prepare import require

PAIRS=(('B','A'),('E','B'),('V','E'),('V','R'),('V','J'))
SETS=('planned','through_intake')
FIELDS=('observed','lower','upper')


def floor(n,available):
    """Check the original nine-tenths sensitivity constraint by integer counting."""
    require(type(n) is int and type(available) is int and n>0 and 0<=available<=n,
            'Invalid AD counts')
    k=(9*n+9)//10
    require(10*(k-1)<9*n<=10*k,'Incorrect required count')
    return dict(total=n,available=available,maximum=available/n,required=k,
                shortfall=max(k-available,0),possible=k<=available)


def binary(flag,n):
    v=np.asarray(flag)
    require(v.dtype==bool and v.shape==(n,),'Expected one availability flag per record')
    return v


def stages(y,intake,scored):
    """Pair loss by stage is additive. Do not count a pair twice."""
    y=statistics.labels(y)
    intake=binary(intake,len(y))
    scored=binary(scored,len(y))
    require(set(y)=={0,1} and np.all(intake|~scored),'Missing class or conflicting scan status')
    out={}
    for label,name in [(0,'cn'),(1,'ad')]:
        mask=(y==label)
        n=int(mask.sum())
        valid=int((mask&intake).sum())
        good=int((mask&scored).sum())
        out[name]=dict(n=n,intake_failure=n-valid,through_intake=valid,
                       technical_failure=valid-good,scored=good,maximum=good/n)
    total,passed,both=(out['ad'][key]*out['cn'][key] for key in ('n','through_intake','scored'))
    require(total>=passed>=both>0,'No usable pairs')
    out['pairs']=dict(total=total,after_intake=passed,scored=both,
                      lost_at_intake=total-passed,lost_after_intake=passed-both)
    return out


def complete(y,z,favorable):
    """Use ranks and two outside positions to attain either extreme without overflow."""
    y=statistics.labels(y)
    z=np.asarray(z,'d')
    require(type(favorable) is bool and y.shape==z.shape and not np.isinf(z).any(),
            'Invalid completion inputs')
    ok=np.isfinite(z)
    levels=np.unique(z[ok])
    known=np.searchsorted(levels,z)+1
    position=np.where(y==int(favorable),len(levels)+1,0)
    return np.where(ok,known,position)


def endpoints(y,z):
    """Preserve known ranks and ties. Missing raw scores may be any real number."""
    y=statistics.labels(y)
    z=np.asarray(z,'d')
    require(y.shape==z.shape and 2<=len(y)<=281 and set(y)=={0,1} and
            not np.isinf(z).any(),'Invalid ranking input')
    known=np.isfinite(z)
    a,b=[z[(y==v)&known] for v in (1,0)]
    total=int(y.sum())*int(len(y)-y.sum())
    pairs=len(a)*len(b)
    require(0<pairs<=total,'Cannot measure observed ranking')
    wins=int(np.count_nonzero(a[:,None]>b))
    ties=int(np.count_nonzero(a[:,None]==b))
    twice=2*wins+ties
    details=dict(all_pairs=total,observed_pairs=pairs,unseen_pairs=total-pairs,
                 wins=wins,ties=ties,losses=pairs-wins-ties)
    limits=dict(observed=Fraction(twice,2*pairs),lower=Fraction(twice,2*total),
                upper=Fraction(twice+2*(total-pairs),2*total))
    require(0<=limits['lower']<=limits['observed']<=limits['upper']<=1 and
            limits['upper']-limits['lower']==Fraction(total-pairs,total) and
            details['losses']>=0,'Invalid ranking interval')
    checks={'observed':statistics.auc(y[known],z[known])}
    for key in ('lower','upper'):
        checks[key]=statistics.auc(y,complete(y,z,key=='upper'))
    require(all(checks[k]==float(v) for k,v in limits.items()),'Different reference ranking')
    return details,limits


def difference(a,b):
    require(set(a)==set(b)==set(FIELDS),'Inconsistent endpoints')
    v=dict(observed=a['observed']-b['observed'],lower=a['lower']-b['upper'],
           upper=a['upper']-b['lower'])
    require(-1<=v['lower']<=v['observed']<=v['upper']<=1,'Difference outside bounds')
    return v


def numbers(v):
    return {**{k:float(v[k]) for k in FIELDS},'width':float(v['upper']-v['lower'])}


def panel(y,inputs):
    missing={k:np.isnan(np.asarray(z,'d')) for k,z in inputs.items()}
    out,counts={},{}
    for key,z in inputs.items():
        counts[key],out[key]=endpoints(y,z)
    comparisons={}
    for a,b in PAIRS:
        require(a in out and b in out and np.array_equal(missing[a],missing[b]),
                'Different omission sets')
        v=difference(out[a],out[b])
        n=counts[a]['all_pairs']
        s=counts[a]['observed_pairs']
        observed=v['observed']
        require(v['upper']==observed*s/n+Fraction(n-s,n) and
                v['lower']==observed*s/n-Fraction(n-s,n),'Paired endpoints disagree')
        comparisons[a+'-'+b]=v
    return dict(models=out,contrasts=comparisons),counts


def show(series):
    return {category:{k:numbers(v) for k,v in records.items()} for category,records in series.items()}


def average(tables,groups):
    require(len(groups)>0 and len(set(groups))==len(groups) and set(groups)<=set(tables),
            'Unknown averaging groups')
    out={}
    for kind in ('models','contrasts'):
        shared=set.intersection(*(set(tables[g][kind]) for g in groups))
        out[kind]={}
        for arm in sorted(shared):
            parts=[tables[g][kind][arm] for g in groups]
            out[kind][arm]={k:sum((v[k] for v in parts),Fraction())/len(groups) for k in FIELDS}
    for a,b in PAIRS:
        require(out['contrasts'][a+'-'+b]==difference(out['models'][a],out['models'][b]),
                'Difference of averages changed')
    return show(out)


def verified_value(summary,reference):
    value=reference['estimate']
    require(type(value) is float and math.isfinite(value) and
            abs(summary['observed']-value)<1.e-12,
            'Complete-case ranking differs from L1')
