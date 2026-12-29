"""WHV-P2 prespecified internal metrics with one threshold per outer fold."""
from __future__ import annotations
import numpy as np
from cortex.study import statistics as stats
from cortex.study.prepare import require


def mean(values):
    y=np.asarray(values,dtype='d')
    return float(y[np.isfinite(y)].mean()) if np.isfinite(y).any() else None


def ratio(a,b):
    return float(a/b) if b else None


def predictions(y,p,t):
    y = stats.labels(y)
    p,t = np.asarray(p,'d'),np.broadcast_to(np.asarray(t,'d'),y.shape)
    ok = np.isfinite(p)
    require(p.shape==y.shape and not np.isinf(p).any() and np.all((p[ok]>=0)&(p[ok]<=1))
            and np.all((t>=0)&(t<=1)) and set(y)=={0,1},'Invalid score, class or cutoff')
    return y,p,t,ok,ok&((p>=t)==y)


def details(y,p,t):
    y,p,t,ok,hit = predictions(y,p,t)
    tp,tn = [int(hit[y==k].sum()) for k in (1,0)]
    pos,neg = int((y==1).sum()),int((y==0).sum())
    fp,fn = [int((ok&~hit)[y==k].sum()) for k in (0,1)]
    se,sp = tp/pos,tn/neg
    accepted_balanced = None
    if (tp+fn) and (tn+fp):
        accepted_balanced = .5*(tp/(tp+fn)+tn/(tn+fp))
    return dict(n=len(y),scored=int(ok.sum()),coverage=float(ok.mean()),ad=pos,cn=neg,
                tp=tp,tn=tn,fp=fp,fn=fn,ad_failed=pos-tp-fn,cn_failed=neg-tn-fp,
                correct=tp+tn,accuracy=float(hit.mean()),balanced_accuracy=.5*(se+sp),
                sensitivity=se,specificity=sp,sensitivity_ci=stats.exact(tp,pos),specificity_ci=stats.exact(tn,neg),
                ppv=ratio(tp,tp+fp),npv=ratio(tn,tn+fn),accepted_accuracy=mean(hit[ok]),
                accepted_balanced=accepted_balanced,auroc=stats.auc(y[ok],p[ok]),
                auprc=stats.average_precision(y[ok],p[ok]),brier=mean((y[ok]-p[ok])**2),
                mean_score=mean(p),standard_deviation=float(p[ok].std(ddof=1)) if ok.sum()>1 else None,
                absolute_distance_from_half=mean(abs(p-.5)),score_ad=mean(p[y==1]),score_cn=mean(p[y==0]),
                cutoffs=sorted(set(t.tolist())),collapsed=not ((tp+fp) and (tn+fn)))


def draws(y,reps=10000,seed=74511):
    y = stats.labels(y)
    require(len(set(y))==2,'Two classes required')
    rng = np.random.default_rng(seed)
    return [np.vstack((np.flatnonzero(y==k),
                       rng.choice(np.flatnonzero(y==k),(reps,int((y==k).sum())),replace=True)))
            for k in (0,1)]


def summarize(a,groups,balanced=False):
    """Mean and paired interval. NaN marks unavailable participant summaries."""
    x = np.asarray(a,dtype=float)
    require(x.ndim==1 and len(x)==sum(g.shape[1] for g in groups) and not np.isinf(x).any(),
            'Participant count mismatch')
    n = int(np.isfinite(x).sum())
    result = dict(mean=mean(x),n=n,missing=len(x)-n,ci=None,valid_resamples=0)
    if balanced:
        require(n==len(x),'Failures must count as errors when calculating balanced accuracy')
        result['mean'] = .5*sum(float(x[g[0]].mean()) for g in groups)
        sims = .5*sum(x[g[1:]].mean(1) for g in groups)
    else:
        stacked = x[np.concatenate(groups,axis=1)[1:]]
        counts = np.isfinite(stacked).sum(1)
        sims = np.nansum(stacked,axis=1)[counts>0]/counts[counts>0]
    if n>1 and len(sims)>1:
        result.update(ci=np.quantile(sims,[.025,.975]).tolist(),valid_resamples=len(sims))
    return result


def comparison(y,a,b,groups):
    """Return the effect of replacing B with A, always A minus B."""
    _,pa,_,oka,hita = predictions(y,*a)
    _,pb,_,okb,hitb = predictions(y,*b)
    delta = hita.astype(float)-hitb
    return dict(balanced=summarize(delta,groups,True),
                accuracy=summarize(delta,groups),coverage=summarize(oka.astype(float)-okb,groups),
                score=summarize(pa-pb,groups),
                gained=int(np.sum(delta==1)),lost=int(np.sum(delta==-1)))


def nested_metrics(y,results,reps=10000):
    groups = draws(y,reps)
    values = {k:(r['probability'],r['thresholds']) for k,r in results.items()}
    models = {k:details(y,*v) for k,v in values.items()}
    for name,(p,t) in values.items():
        models[name]['balanced_interval'] = summarize(predictions(y,p,t)[-1],groups,True)['ci']
    pairs = [('B','A'),('C','B'),('D','B'),('E','D'),('F','E'),('E','regional'),('E','age')]
    diff = {a+'_'+b:comparison(y,values[a],values[b],groups) for a,b in pairs}
    return dict(models=models,differences=diff,selected=results['choose_DE']['chosen'])


def score_changes(y,x,t,groups):
    require(x.ndim==2 and x.shape==(len(y),4),'Expected one clean and three stressed scores')
    p = x[:,0]
    calls = x>=np.asarray(t)[:,None]
    ok = np.isfinite(x)
    hit = ok & (calls==np.asarray(y)[:,None])
    delta = x[:,1:]-p[:,None]
    crossed = np.where(np.isfinite(delta),calls[:,1:]!=calls[:,0:1],np.nan)
    data = dict(shift=delta,absolute=np.abs(delta),switch=crossed)
    avg = {k:summarize(a.mean(1),groups) for k,a in data.items()}
    avg.update(balanced=summarize(hit[:,1:].mean(1),groups,True),
               coverage=summarize(ok[:,1:].mean(1),groups))
    return data,avg,hit.astype(float)


def stressed(y,matrices,cut,levels,reps=10000):
    groups = draws(y,reps)
    results,changes,hits = {},{},{}
    require(len(levels)==4 and len(set(levels))==4,'Wrong stress columns')
    for arm in ('E','F'):
        x = np.array(matrices[arm],dtype='d')
        data,avg,hit = score_changes(y,x,cut[arm],groups)
        hits[arm] = hit
        changes[arm] = data
        cases = {}
        for j,level in enumerate(levels):
            info = details(y,x[:,j],cut[arm])
            if j:
                info.update({k:summarize(a[:,j-1],groups) for k,a in data.items()})
            cases[level] = info
        results[arm] = dict(views=cases,average=avg)
    diff = {k:summarize((changes['F'][k]-changes['E'][k]).mean(1),groups) for k in changes['F']}
    err = hits['F']-hits['E']
    diff.update(clean_balanced=summarize(err[:,0],groups,True),
                stressed_balanced=summarize(err[:,1:].mean(1),groups,True))
    diff['views'] = {v:comparison(y,(np.asarray(matrices['F'])[:,i],cut['F']),
                                    (np.asarray(matrices['E'])[:,i],cut['E']),groups)
                     for i,v in enumerate(levels)}
    return dict(arms=results,difference=diff)


def advance(data):
    """For fresh testing only. Evaluation requires all criteria."""
    f,e = [data['arms'][k] for k in ('F','E')]
    change = data['difference']
    ci = change['absolute']['ci']
    af,ae = [q['views']['clean']['auroc'] for q in (f,e)]
    criteria = dict(less_drift=ci is not None and ci[1]<0,
                    clean_accuracy=change['clean_balanced']['mean']>=0,
                    stressed_accuracy=change['stressed_balanced']['mean']>=0,
                    coverage=all(f['views'][k]['scored']>=e['views'][k]['scored'] for k in e['views']),
                    discrimination=af is not None and ae is not None and af>=ae-.02,
                    both_classes=all(not v['collapsed'] for v in f['views'].values()))
    return dict(criteria=criteria,recommend_fresh_test=all(criteria.values()))
