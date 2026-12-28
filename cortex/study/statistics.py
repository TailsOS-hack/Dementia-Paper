"""Participant-level statistics for the development pilot and future evaluations."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import beta, rankdata


def labels(y):
    v = np.asarray(y)
    if v.ndim != 1 or not set(v.tolist()).issubset({0,1}) or not len(v):
        raise ValueError('Expected only the binary AD and CN roles.')
    return v.astype(int)


def _binary(y, pred):
    y, p = labels(y), np.asarray(pred, float)
    if p.shape != y.shape or np.isinf(p).any() or np.any((p<0) | (p>1)):
        raise ValueError('Invalid probability vector. Use NaN for a missing score.')
    return y, p


def logistic(x, y, penalty, prior=None, min_slope=None):
    """Penalized binomial fit. Intercept is the final coefficient."""
    y = labels(y)
    x = np.asarray(x, np.float64)
    if x.ndim != 2 or x.shape[0] != len(y) or not np.isfinite(x).all() or len(set(y)) != 2:
        raise ValueError('Invalid logistic fit.')
    design = np.c_[x, np.ones(len(x))]
    prior = np.zeros(design.shape[1]) if prior is None else np.asarray(prior)
    def loss_gradient(w):
        eta = design@w
        delta = w-prior
        nll = (np.logaddexp(0.,eta)-y*eta).sum()+.5*(penalty*delta**2).sum()
        grad = design.T@(expit(eta)-y) + penalty*delta
        return nll, grad
    constraints = [(None,None)]*len(prior)
    if min_slope is not None:
        constraints[0] = (min_slope,None)
    result = minimize(loss_gradient, prior, bounds=constraints, jac=True, method='L-BFGS-B',
                      options=dict(maxiter=500,ftol=1e-12))
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('Logistic fit did not converge.')
    return result.x


def operating_point(y, p, target=.9):
    y,p = _binary(y,p)
    if np.unique(y).size != 2 or np.unique(p[np.isfinite(p)]).size < 2:
        raise ValueError('Both classes and varying scores required.')
    choices = []
    for t in np.unique(p[np.isfinite(p)]):
        sens = float(np.mean(p[y==1] >= t))
        spec = float(np.mean(p[y==0] < t))
        if sens >= target:
            choices.append((spec, float(t)))
    if not choices:
        raise ValueError('Sensitivity infeasible with all eligible denominators.')
    return max(choices)[1]


def calibrate(y, logits):
    y = labels(y)
    values = np.asarray(logits, 'd')
    if not np.isfinite(values).all() or np.ptp(values) < 1e-6:
        raise ValueError('Calibration requires finite, variable out-of-fold scores.')
    # Weak prior centred at identity. Never reverse ranking to rescue a model.
    a,b = logistic(values[:,None],y,np.array([1.,.25]),np.array([1.,0.]),.01)
    p = expit(a*values+b)
    return dict(slope=float(a), offset=float(b), threshold=operating_point(y,p),
                floor_bound=bool(a<=.0100001)), p


def exact(success, n, alpha=.05):
    if not n:
        return None
    lo = 0. if not success else beta.ppf(alpha/2, success, n-success+1)
    hi = 1. if success==n else beta.ppf(1-alpha/2, success+1, n-success)
    return [float(lo),float(hi)]


def correctness(y,p,t):
    y,p = _binary(y,p)
    return np.isfinite(p) & ((p>=t)==y)


def auc(y,p):
    pos, neg = y==1,y==0
    a,b = int(pos.sum()), int(neg.sum())
    if not (a and b):
        return None
    return float((rankdata(p)[pos].sum()-a*(a+1)/2)/(a*b))


def average_precision(y,p):
    if len(set(y))<2:
        return None
    idx = np.argsort(-p,kind='stable')
    # Pool ties at the same threshold.
    end = np.r_[np.nonzero(np.diff(p[idx]))[0], len(p)-1]
    tp = np.cumsum(y[idx])[end]
    return float((np.diff(np.r_[0,tp]) * (tp/(end+1))).sum()/tp[-1])


def evaluate(y,p,t):
    if not np.isfinite(t) or not 0 <= t <= 1:
        raise ValueError('Invalid operating point.')
    y,p = _binary(y,p)
    valid = np.isfinite(p)
    hit = correctness(y,p,t)
    rec = dict(n=len(y),scored=int(valid.sum()),failed=int((~valid).sum()),
               coverage=float(valid.mean()),threshold=float(t),
               correct=int(hit.sum()),accuracy=float(hit.mean()),
               accepted_accuracy=float(hit[valid].mean()) if valid.any() else None)
    parts = []
    for k,field,short in [(1,'sensitivity','ad'),(0,'specificity','cn')]:
        rows = y==k
        n,correct = int(rows.sum()),int(hit[rows].sum())
        rec.update({field:correct/n if n else None, field+'_ci':exact(correct,n),
                    short:n,short+'_failures':int((rows & ~valid).sum())})
        if n:
            parts.append(correct/n)
    rec.update(tp=int(((y==1)&hit).sum()),tn=int(((y==0)&hit).sum()),
               fn=int(((y==1)&valid&~hit).sum()),fp=int(((y==0)&valid&~hit).sum()))
    ys,ps = y[valid],p[valid]
    rec['balanced_accuracy'] = float(np.mean(parts)) if len(parts)==2 else None
    rec['accepted_balanced_accuracy'] = (float(np.mean([hit[valid & (y==i)].mean() for i in (0,1)]))
                                        if np.unique(ys).size==2 else None)
    rec.update(auroc=auc(ys,ps),average_precision=average_precision(ys,ps),
               brier=float(np.mean((ps-ys)**2)) if len(ys) else None)
    rec['reliability'] = []
    for index in range(5):
        pick = np.minimum((5*ps).astype(int),4)==index
        if pick.any():
            rec['reliability'].append([int(pick.sum()),float(ps[pick].mean()),float(ys[pick].mean())])
    rec['calibration_fit'] = None
    if len(ys)>=20 and np.unique(ys).size==2 and len(np.unique(ps))>=3:
        # Do not report finite maximum-likelihood coefficients for separation.
        if ps[ys==1].min()<ps[ys==0].max() and ps[ys==0].min()<ps[ys==1].max():
            x = logit(ps.clip(1e-6,1-1e-6))
            try:
                slope,intercept = logistic(x[:,None],ys,np.zeros(2))
                rec['calibration_fit'] = dict(slope=float(slope),intercept=float(intercept))
            except ValueError:
                pass
    return rec


def paired(y, site, person, p_b, t_b, p_a, t_a, reps=10000, seed=811):
    """Equal sites, equal classes, same people, including failed scans."""
    y,site,person = labels(y),np.asarray(site),np.asarray(person)
    if (site.shape!=y.shape or person.shape!=y.shape or len(np.unique(person))!=len(y)
            or any(i is None or str(i).strip() in ('','nan') for i in [*person,*site])):
        raise ValueError('Unique global people and valid sites required.')
    delta = correctness(y,p_b,t_b).astype(float) - correctness(y,p_a,t_a)
    rng = np.random.default_rng(seed)
    all_draws = np.zeros(reps)
    parts = {}
    minimum = len(y)
    for s in sorted(set(site)):
        per_site = np.zeros(reps)
        point = 0.
        for k in (0,1):
            a = delta[(site==s)&(y==k)]
            if not len(a):
                raise ValueError('A site lacks a class.')
            minimum = min(minimum,len(a))
            point += float(a.mean())/2
            # Resampling the observed differences is equivalent to sampling
            # the same person once for both models on every draw.
            for start in range(0, reps, 256):
                b = min(256,reps-start)
                per_site[start:start+b] += rng.choice(a,(b,len(a))).mean(1)/2
        parts[str(s)]=dict(delta=point,ci=np.quantile(per_site,[.025,.975]).tolist())
        all_draws += per_site/len(set(site))
    return dict(sites=parts,delta=float(np.mean([v['delta'] for v in parts.values()])),
                ci=np.quantile(all_draws,[.025,.975]).tolist(), minimum_cell=minimum,
                degenerate=bool(np.ptp(all_draws)<1e-10), draws=reps)


def mci_summary(p,t):
    """Descriptive score behavior only. No binary truth input exists here."""
    p = np.asarray(p,float)
    if p.ndim!=1 or np.isinf(p).any() or np.any((p<0)|(p>1)) or not 0<=t<=1:
        raise ValueError('Invalid MCI inputs.')
    v = p[np.isfinite(p)]
    above = int((v>=t).sum())
    return dict(eligible=len(p),scored=len(v),failed=len(p)-len(v),above=above,
                quartiles=np.quantile(v,[.25,.5,.75]).tolist() if len(v) else None,
                fraction=above/len(v) if len(v) else None,interval=exact(above,len(v)))
