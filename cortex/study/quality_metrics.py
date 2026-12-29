"""Participant-clustered estimates for WHV-Q1. One draw retains all visits."""
from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr


def ratio(a,b):
    a,b = np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b>0)


def auc_weighted(y,p,w):
    """Weighted concordance for each bootstrap resample, retaining ties."""
    y,p = np.asarray(y),np.asarray(p,dtype='d')
    good = np.flatnonzero(np.isfinite(y)&np.isfinite(p))
    if not len(good):
        return np.full(w.shape[0],np.nan)
    order = good[np.argsort(p[good],kind='stable')]
    boundaries = np.r_[0,1+np.flatnonzero(np.diff(p[order]))]
    positive = np.add.reduceat(w[:,order]*(y[order]==1),boundaries,axis=1)
    negative = np.add.reduceat(w[:,order]*(y[order]==0),boundaries,axis=1)
    concordant = (positive*(np.cumsum(negative,axis=1)-.5*negative)).sum(1)
    return ratio(concordant,positive.sum(1)*negative.sum(1))


def rates(y,p,cut,best,w):
    pos,neg = y==1,y==0
    flag,passed = p>=cut,p<cut
    counted = lambda use:w[:,use].sum(1)
    sens = ratio(counted(pos&flag),counted(pos))
    spec = ratio(counted(neg&passed),counted(neg))
    return dict(sensitivity=sens,specificity=spec,balanced=(sens+spec)*.5,
                coverage=ratio(counted(np.isfinite(p)),w.sum(1)),
                auc=auc_weighted(y,p,w),best_false_alarm=ratio(counted(best&flag),counted(best)))


def finite(x):
    return float(x) if np.isfinite(x) else None


def evaluate(participant,y,p,cut,best,reps=10000,seed=199304):
    y,p,best = np.asarray(y,'d'),np.asarray(p,'d'),np.asarray(best,bool)
    if (y.ndim!=1 or len(participant)!=len(y) or y.shape!=p.shape or best.shape!=y.shape or
            not len(y) or np.isinf(p).any() or np.isinf(y).any() or not (0<=cut<=1) or
            not set(np.unique(y[np.isfinite(y)])).issubset({0.,1.}) or
            not np.all((p[np.isfinite(p)]>=0)&(p[np.isfinite(p)]<=1))):
        raise ValueError('Invalid image quality results')
    persons,idx = np.unique(participant,return_inverse=True)
    n = len(persons)
    rng = np.random.default_rng(seed)
    point = rates(y,p,cut,best,np.ones((1,len(y)),dtype=np.int64))
    draws = {k:[] for k in point}
    for start in range(0,reps,250):
        size = min(reps-start,250)
        counts = rng.multinomial(n,np.full(n,1./n),size=size)
        for k,v in rates(y,p,cut,best,counts[:,idx]).items():
            draws[k].extend(v[np.isfinite(v)])
    results = {}
    for k,v in draws.items():
        results[k] = dict(estimate=finite(point[k][0]),valid=len(v),
                          ci=np.quantile(v,[.025,.975]).tolist() if n>=2 and len(v)>=2 else None)
    result = dict(measures=results,total=len(p),people=n,reps=reps,seed=seed,threshold=cut)
    for group,mask in {'all':np.ones(len(y),bool),'severe':y==1,'other':y==0,
                       'missing':~np.isfinite(y),'best':best}.items():
        result[group] = dict(n=int(mask.sum()),scored=int(np.isfinite(p[mask]).sum()),
                             flagged=int(np.sum(p[mask]>=cut)),clear=int(np.sum(p[mask]<cut)))
    result['eligible'] = eligible(results)
    return result


def eligible(measures):
    levels = {'coverage':.90,'sensitivity':.85,'specificity':.75}
    if any(measures[k]['estimate'] is None or measures[k]['estimate']<v for k,v in levels.items()):
        return False
    best = measures['best_false_alarm']['estimate']
    bounds = measures['balanced']['ci']
    return best is not None and best<=.10 and bounds is not None and bounds[0]>.70


def describe(group,p,cut):
    a,p = np.asarray(group),np.asarray(p,dtype='d')
    result = {}
    for g in sorted(set(a)):
        subset = p[a==g]
        clean = subset[np.isfinite(subset)]
        q = np.quantile(clean,[.25,.5,.75]).tolist() if len(clean) else None
        result[str(g)] = dict(total=len(subset),scored=len(clean),flagged=int(np.sum(clean>=cut)),q=q)
    return result


def ordering(ratings,p,cut):
    """Use original rating directions without assigning missing judgments to a class."""
    x,v = np.asarray(ratings,'d'),np.asarray(p,'d')
    use = np.isfinite(x)&np.isfinite(v)
    rho = None
    if use.sum()>=2 and np.ptp(x[use])>0 and np.ptp(v[use])>0:
        rho = finite(spearmanr(x[use],v[use]).statistic)
    return dict(n=int(use.sum()),rho=rho,unknown=int((~np.isfinite(x)).sum()),
                grades=describe(['unknown' if not np.isfinite(z) else str(int(z)) for z in x],v,cut))
