"""Paired age shift, clinical feasibility criteria and exploratory contrasts for G1."""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy.stats import rankdata

from cortex.study import norm_seal,paired_report,paired_stats as p,statistics as stats
from cortex.study.prepare import require

ARMS = norm_seal.ALL
CONTRASTS = (('G','F'),('H','E'),('G','E'))


def intervals(v):
    values = np.asarray(v,dtype='d')
    finite = values[1:][np.isfinite(values[1:])]
    point = float(values[0]) if np.isfinite(values[0]) else None
    valid = len(finite)
    ci = np.quantile(finite,[.025,.975]).tolist() if point is not None and valid>1 else None
    return dict(estimate=point,ci=ci,valid_resamples=valid)


def estimate_rows(age,score):
    """Average ranks account for ties, including those caused by resampling."""
    require(age.shape==score.shape and age.ndim==2 and np.isfinite(age).all() and
            np.isfinite(score).all() and np.min(score)>=0 and np.max(score)<=1,
            'Wrong rank inputs')
    x = rankdata(age,axis=1,method='average')
    y = rankdata(score,axis=1,method='average')
    x -= x.mean(1,keepdims=True)
    y -= y.mean(1,keepdims=True)
    denom = np.sqrt((x*x).sum(1)*(y*y).sum(1))
    rho = np.divide((x*y).sum(1),denom,out=np.full(len(x),np.nan),where=denom>0)
    centered = (age-age.mean(1,keepdims=True))/10.
    den = (centered**2).sum(1)
    slope = np.divide((centered*score).sum(1),den,out=np.full(len(x),np.nan),where=den>0)
    return rho,slope


def technical(rows,cutoffs,reps=10000,seed=416701):
    """Use a common set of accepted subjects across all arms for every contrast."""
    require(len(rows)==len({r['index'] for r in rows}) and set(cutoffs)==set(ARMS) and
            all(0<=v<=1 for v in cutoffs.values()),'Wrong linkage or thresholds')
    keep = [r for r in rows if r['accepted']]
    n = len(keep)
    out = dict(eligible=len(rows),accepted=n,coverage=p.ratio(n,len(rows)),models={},
               failures=dict(Counter(r['failure'] for r in rows if not r['accepted'])),
               support={k:sum(r['coverage'][k] for r in keep) for k in ('brain','covered','acquired')},
               seed=seed,replicates=reps,differences={},estimable=False)
    if n<2:
        return out
    age = np.asarray([v['age'] for v in keep],'d')
    require(np.isfinite(age).all() and np.min(age)>=18,'Only adults with known age')
    out['age'] = dict(low=float(age.min()),high=float(age.max()),mean=float(age.mean()))
    indices = np.vstack([np.arange(n),np.random.default_rng(seed).integers(0,n,(reps,n))])
    correlations = {}
    values = {}
    for arm in ARMS:
        a = np.asarray([v['scores'][arm] for v in keep],'d')
        rho,slope = np.hstack([np.array(estimate_rows(age[ix],a[ix]))
                               for ix in np.array_split(indices,(reps//512)+1)])
        k = int((a>=cutoffs[arm]).sum())
        out['models'][arm] = dict(spearman=intervals(rho),slope_decade=intervals(slope),
                mean=intervals(a[indices].mean(1)),sd=float(a.std(ddof=1)),
                minimum=float(a.min()),maximum=float(a.max()),cutoff=cutoffs[arm],
                threshold_count=k,threshold_fraction=k/n,threshold_ci=stats.exact(k,n))
        correlations[arm] = rho
        values[arm] = a
    for new,old in CONTRASTS:
        change = np.abs(correlations[new])-np.abs(correlations[old])
        shift = values[new]-values[old]
        out['differences'][new+'_'+old] = dict(absolute_age=intervals(change),
                                               signed_score=intervals(shift[indices].mean(1)))
    main = out['differences']['G_F']['absolute_age']
    out['estimable'] = bool(n>=30 and main['ci'] is not None and
                            main['valid_resamples']>=.95*reps and
                            all(np.ptp(values[k])>0 for k in ('F','G')))
    return out


def clinical(y,people,cuts,reps=10000,contrasts=CONTRASTS):
    """Use the same P2 paired-resampling implementation for each G1 contrast."""
    matrices = {a:[[r[k].get(a) for k in paired_report.LEVELS] for r in people] for a in cuts}
    results = dict(arms={},differences={})
    for new,old in contrasts:
        pair = p.stressed(y,{'F':matrices[new],'E':matrices[old]},
                          {'F':cuts[new],'E':cuts[old]},paired_report.LEVELS,reps)
        for actual,alias in ((new,'F'),(old,'E')):
            item = pair['arms'][alias]
            if actual in results['arms']:
                require(item==results['arms'][actual],'Inconsistent paired comparison')
            results['arms'][actual] = item
        results['differences'][new+'_'+old] = pair['difference']
    return results


def advance(data,age):
    """Priority for further testing, never a deployment decision."""
    g,f = (data['arms'][a] for a in ('G','F'))
    delta = data['differences']['G_F']
    af,ag = (m['views']['clean']['auroc'] for m in (f,g))
    drift = delta['absolute']['mean']
    lower_age = False
    spread = False
    if age['estimable']:
        ci = age['differences']['G_F']['absolute_age']['ci']
        lower_age = ci is not None and ci[1]<0
        spread = age['models']['G']['sd']>=.8*age['models']['F']['sd']>0
    criteria = dict(lower_absolute_age=lower_age,score_variability=spread,
                    clean_accuracy=delta['clean_balanced']['mean']>=0,
                    stressed_accuracy=delta['stressed_balanced']['mean']>=0,
                    coverage=all(g['views'][k]['scored']>=f['views'][k]['scored'] for k in f['views']),
                    discrimination=af is not None and ag is not None and ag>=af-.02,
                    mean_absolute_drift=drift is not None and drift<=0,
                    both_classes=all(not v['collapsed'] for v in g['views'].values()))
    return dict(criteria=criteria,recommend_fresh_test=all(criteria.values()))
