"""Descriptive comparisons for MiND. No classifier fitting or outcomes."""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy.stats import norm

from cortex.study.mind_fetch import PRE, POST, GROUPS
from cortex.study.statistics import exact

ARMS = 'ABCDE'


def distribution(values):
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    q = np.quantile(valid,[.25,.50,.75]) if valid else [None]*3
    return dict(n=len(valid), missing=len(values)-len(valid),
                mean=float(np.mean(valid)) if valid else None, median=q[1],iqr=[q[0],q[2]])


def percentile(v):
    return np.quantile(v,[.025,.975]).tolist()


def draws(vals, rng, reps):
    result = np.empty(reps)
    for start in range(0,reps,256):
        m = min(256,reps-start)
        result[start:start+m] = rng.choice(vals,(m,len(vals))).mean(axis=1)
    return result


def contrast(one,two,reps=10000):
    """Difference in two sample means. Each list contains one score per person."""
    result = dict(n=[len(one),len(two)],estimate=None,ci=None)
    if min(len(one),len(two))>=2:
        rng = np.random.default_rng(680212)
        diff = draws(one,rng,reps)-draws(two,rng,reps)
        result.update(estimate=float(np.mean(one)-np.mean(two)),ci=percentile(diff))
    return result


def paired(people,b,a,reps):
    values = [q['arms'][b]['p']-q['arms'][a]['p'] for q in people
              if b in q['arms'] and a in q['arms']]
    result = distribution(values)
    result['ci'] = percentile(draws(values,np.random.default_rng(12078),reps)) if len(values)>1 else None
    return result


def hc3(x,y):
    """OLS coefficient for column one, with HC3 sandwich uncertainty.

    Column zero is a constant. Limit leverage to less than 0.5 and require
    both groups, complete rank and a finite positive standard error.
    """
    x,y = np.asarray(x,dtype='d'),np.asarray(y,dtype='d')
    missing = dict(estimate=None,ci=None,estimable=False)
    if (x.ndim!=2 or len(x)<20 or y.shape!=(len(x),) or x.shape[1]<2 or
            not np.isfinite(x).all() or not np.isfinite(y).all() or
            set(x[:,1])!={0.,1.} or min(Counter(x[:,1]).values())<5):
        return missing
    u, s, vt = np.linalg.svd(x,full_matrices=False)
    if s[-1] <= 1e-10*s[0]:
        return missing
    leverage = (u**2).sum(axis=1)
    if leverage.max()>=.50:
        return missing
    influence = np.einsum('ik,jk->ij',vt.T/s,u)
    beta = np.einsum('ij,j->i',influence,y)
    residual = y-np.einsum('ij,j->i',x,beta)
    robust_se = float(np.linalg.norm(influence[1] * residual / (1.-leverage)))
    if not np.isfinite(robust_se) or robust_se < 1e-12:
        return missing
    radius = norm.ppf(.975)*robust_se
    return dict(estimate=float(beta[1]),ci=[float(beta[1]-radius),float(beta[1]+radius)],
                estimable=True,se=robust_se,max_leverage=float(leverage.max()))


def adjusted(rows):
    good = [q for q in rows if 'E' in q.get('arms',{}) and q['scanner_upgrade']==POST and
            q['sex'] in ('M','F') and q['age'] not in ('n/a','89+') and
            q['education_years'] not in ('n/a','Not Provided','') and q['group'] in GROUPS]
    x = [[1.,int(q['group']=='MCI'),float(q['age'])-70,int(q['sex']=='F'),
          float(q['education_years'])-16] for q in good]
    result = hc3(x,[q['arms']['E']['p'] for q in good])
    result.update(n=len(good),counts=dict(Counter(q['group'] for q in good)))
    return result


def arm_result(group,k,threshold):
    rows = [r['arms'][k] for r in group if k in r.get('arms',{})]
    p = [r['p'] for r in rows]
    n = len(rows)
    above = sum(v>=threshold for v in p)
    return dict(n=n,failed=len(group)-n,score=distribution(p),above=above,
                threshold_fraction=above/n if n else None,interval=exact(above,n),
                blank=sum(r.get('positive') is False for r in rows),
                unavailable=sum(r.get('positive') is None for r in rows),
                map_rank=distribution([r.get('stability') for r in rows]),
                positive_overlap=distribution([r.get('dice') for r in rows]),
                outside=distribution([r.get('outside') for r in rows]),
                replay_max=max((r['parity'] for r in rows if 'parity' in r),default=None))


def cohort(rows, thresholds, reps):
    complete = [r for r in rows if r['accepted']]
    result = dict(total=len(rows),preprocessed=len(complete),
                  extracted=sum(len(r['arms'])==len(ARMS) for r in complete),
                  errors=dict(Counter(r['failure'] for r in rows if not r['accepted'])),
                  paired_b_a=paired(complete,'B','A',reps),paired_e_d=paired(complete,'E','D',reps),
                  tissue_rank=distribution([q.get('d_e') for q in complete]),
                  acquired=sum(q['coverage']['acquired'] for q in complete),
                  covered=sum(q['coverage']['covered'] for q in complete),
                  brain=sum(q['coverage']['brain'] for q in complete),
                  arms={k:arm_result(complete,k,thresholds[k]) for k in ARMS})
    # Every original image that did not yield a score is a failure for coverage.
    for d in result['arms'].values():
        d['failed'] = len(rows)-d['n']
    fields = ('age','sex','education_years','ethnicity','race','scanner_upgrade')
    result['missing'] = {f:sum(q[f] in ('','n/a','Not Provided') for q in rows) for f in fields}
    result['topcoded'] = sum(q['age']=='89+' for q in rows)
    result['age_exact'] = distribution([None if q['age'] in ('89+','n/a') else float(q['age']) for q in rows])
    result['education_code'] = distribution([None if q['education_years']=='n/a' else
                                            float(q['education_years']) for q in rows])
    for key in ('sex','ethnicity','race','scanner_upgrade'):
        detail = {}
        for category in sorted({q[key] for q in rows}):
            subset = [q for q in rows if q[key]==category]
            valid = [q['arms']['E']['p'] for q in subset if 'E' in q.get('arms',{})]
            detail[category] = dict(n=len(subset),scored=len(valid),score=distribution(valid) if len(valid)>=10 else None)
        result[key] = detail
    return result


def summarize(rows, thresholds, reps=10000):
    if any(r['group'] not in GROUPS for r in rows):
        raise ValueError('Only the designated MCI and CN groups are eligible.')
    post = [r for r in rows if r['scanner_upgrade']==POST]
    pre = [r for r in rows if r['scanner_upgrade']==PRE]
    categories = dict(post_mci=[r for r in post if r['group']=='MCI'],
                      post_cn=[r for r in post if r['group']=='CN'],
                      all_mci=[r for r in rows if r['group']=='MCI'],
                      all_cn=[r for r in rows if r['group']=='CN'],
                      pre_cn=[r for r in pre if r['group']=='CN'])
    def scores(key):
        return [v['arms']['E']['p'] for v in categories[key] if 'E' in v.get('arms',{})]
    return dict(thresholds=thresholds, cohorts={k:cohort(v,thresholds,reps) for k,v in categories.items()},
                post=contrast(scores('post_mci'),scores('post_cn'),reps),
                all_periods=contrast(scores('all_mci'),scores('all_cn'),reps),
                cn_post_pre=contrast(scores('post_cn'),scores('pre_cn'),reps),
                adjusted_post=adjusted(post))
