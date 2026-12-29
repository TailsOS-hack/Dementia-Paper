"""WHV-D1 · paired measurement checks and exploratory adjusted associations.

Only private reports. Never pool visits as independent rows, choose cutoffs
from these data or convert continuous PET measurements into clinical labels.
"""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy.stats import rankdata,t

from cortex.geometry import CHANNELS
from cortex.study.attribution import signed_rank,summary
from cortex.study.prepare import require
from cortex.study.statistics import exact

NAMES = ('intercept','decade','decade2','male','education')
REPS=10000


def unique(rows):
    require(len({r['key'] for r in rows})==len(rows),'Repeated people within analysis')


def regression(y,x,names):
    """Economy SVD with HC3 sandwich and two-sided t intervals."""
    y,x=np.asarray(y,'d'),np.asarray(x,'d')
    n,p=x.shape
    require(y.shape==(n,) and p==len(names) and np.isfinite(x).all() and np.isfinite(y).all(),
            'Invalid design')
    out=dict(n=n,estimable=False)
    if n<30 or n<=p or np.ptp(y)<1e-12:
        return dict(out,reason='small or constant response')
    u,s,vt=np.linalg.svd(x,full_matrices=False)
    if s[-1]<=s[0]*max(n,p)*np.finfo(float).eps:
        return dict(out,reason='singular design')
    h=np.einsum('ij,ij->i',u,u)
    if h.max()>=1-1e-10:
        return dict(out,reason='unit leverage')
    pinv=np.einsum('ji,kj,j->ik',vt,u,1/s,optimize=False)
    b=np.einsum('ij,j->i',pinv,y)
    residual=y-np.einsum('ij,j->i',x,b)
    hc3=pinv*(residual/(1-h))[None,:]
    se=np.sqrt(np.sum(hc3**2,axis=1))
    width=t.ppf(.975,n-p)*se
    terms={name:dict(beta=float(v),se=float(err),ci=[float(v-w),float(v+w)])
           for name,v,err,w in zip(names,b,se,width,strict=True)}
    out.update(estimable=True,terms=terms,r2=float(1-np.sum(residual**2)/np.sum((y-y.mean())**2)),
               max_leverage=float(h.max()),df=n-p)
    return out


def covariates(rows):
    age=np.array([(r['age']-70)/10 for r in rows])
    sex=np.array([r['sex']=='m' for r in rows],float)
    education=np.array([r['education'] for r in rows],'d')
    return np.column_stack([np.ones(len(rows)),age,age**2,sex,education-16])


def residual_rank(x,y,z):
    """Rank exposure and response with midranks, partial out the same design."""
    u,s,_=np.linalg.svd(z,full_matrices=False)
    if s[-1]<=s[0]*max(z.shape)*np.finfo(float).eps:
        return None
    def project(a):
        a=rankdata(a)
        coeff=np.einsum('ji,j->i',u,a)
        return a-np.einsum('ij,j->i',u,coeff)
    a,b=project(x),project(y)
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.sum(a*b)/denom) if denom>1e-10 else None


def association(rows,kind='amyloid',age_limit=True,years=1.):
    unique(rows)
    require(kind in ('amyloid','tau') and years in (1.,.5),'Unknown analysis')
    flow=Counter()
    cases=[]
    for r in rows:
        if age_limit and not 56<=r['age']<=89:
            flow['outside_age']+=1
        elif kind not in r['measures']:
            flow['no_link_in_year']+=1
        elif r['measures'][kind]['years']>years:
            flow['over_half_year']+=1
        elif r['education'] is None or r['sex'] not in ('f','m'):
            flow['covariates_missing']+=1
        elif not r['accepted']:
            flow['unscored']+=1
        else:
            cases.append(r)
    require(sum(flow.values())+len(cases)==len(rows),'Flow error')
    result=dict(n=len(cases),initial=len(rows),excluded=dict(flow),estimable=False)
    x=np.array([r['measures'][kind]['value'] for r in cases],'d')
    y=np.array([r['p'] for r in cases],'d')
    if len(x)<2:
        return result
    result.update(rho=signed_rank(x,y),mean=float(x.mean()),sd=float(x.std(ddof=1)),
                  lag_median=float(np.median([r['measures'][kind]['years'] for r in cases])))
    if len(x)<30 or np.ptp(x)<1e-12 or np.ptp(y)<1e-12:
        return result
    exposure=(x-x.mean())/x.std(ddof=1)
    z=covariates(cases)
    for key,n in (('unadjusted',1),('age_only',3),('adjusted',5)):
        result[key]=regression(y,np.c_[z[:,:n],exposure],(*NAMES[:n],'suvr_z'))
    base=regression(y,z,NAMES)
    if result['adjusted']['estimable'] and base['estimable']:
        result.update(estimable=True,delta_r2=result['adjusted']['r2']-base['r2'],
                      confounder_r2=base['r2'],partial_rho=residual_rank(x,y,z))
    return result


def distribution(v):
    if not len(v):
        return dict(n=0)
    a=np.asarray(v,'d')
    require(a.ndim==1 and np.isfinite(a).all(),'Invalid descriptive measure')
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
                iqr=np.quantile(a,[.25,.75]).tolist())


def describe(rows,threshold):
    unique(rows)
    ok=[r for r in rows if r['accepted']]
    p=np.array([r['p'] for r in ok])
    above=int(np.count_nonzero(p>=threshold))
    result=dict(n=len(rows),accepted=len(ok),p=distribution(p),above=above,
                interval=exact(above,len(ok)),age=distribution([r['age'] for r in rows]),
                missing_education=sum(r['education'] is None for r in rows),
                missing_code_ethnicity=sum(r['ethnicity']=='n/a' for r in rows),
                failure=dict(Counter(r['failure'] for r in rows if not r['accepted'])),
                blank=sum(not r['positive'] for r in ok),
                age_rho=signed_rank(np.array([r['age'] for r in ok]),p),
                coverage={key:sum(r['coverage'][key] for r in ok)
                          for key in ('acquired','brain','covered','background')},
                max_parity=max((r['parity'] for r in ok),default=None),
                missing_readout=sum(r['readout'] is None for r in ok))
    fractions={}
    for name in CHANNELS[2:]:
        f=np.array([r['fractions'][name] for r in ok])
        fractions[name]={**distribution(f),'rho':signed_rank(f,p)}
    result['fractions']=fractions
    return result


def at_entry(rows,threshold):
    unique(rows)
    complete=[r for r in rows if r['accepted'] and r['sex'] in ('f','m') and r['education'] is not None]
    groups={}
    for key in ('sex','race','age_group'):
        groups[key]={k:describe([r for r in rows if r[key]==k],threshold)
                     for k in sorted({r[key] for r in rows})}
    return dict(groups=groups,descriptors=regression([r['p'] for r in complete],
                covariates(complete),NAMES))


def yearly(rows,later,threshold,age_limit=False,reps=REPS):
    unique(rows)
    unique(later)
    eligible={r['key']:r for r in rows if not age_limit or 56<=r['age']<=89}
    follow={r['key']:r for r in later}
    require(set(follow)<={r['key'] for r in rows},'Follow-up without baseline')
    pairs=[(r,follow[k]) for k,r in eligible.items() if k in follow and
           r['accepted'] and follow[k]['accepted']]
    years=np.array([b['elapsed'] for _,b in pairs],'d')
    require(np.isfinite(years).all() and np.all(years>0),'Invalid MRI interval')
    p=np.array([a['p'] for a,_ in pairs])
    q=np.array([b['p'] for _,b in pairs])
    changed=(p>=threshold)!=(q>=threshold)
    retained={k:distribution([r['p'] for pid,r in eligible.items() if r['accepted']
             and (pid in follow)==included]) for k,included in (('returned',True),('absent',False))}
    return dict(total=len(eligible),returned=len(set(eligible)&set(follow)),paired=len(pairs),
                elapsed=distribution(years),annual=summary((q-p)/years,n=reps),
                raw=summary(q-p,n=reps),threshold_changes=int(changed.sum()),
                upwards=int(np.sum(changed&(q>=threshold))),interval=exact(int(changed.sum()),len(pairs)),
                entry_by_retention=retained)


def three(waves):
    for rows in waves:
        unique(rows)
    by=[{r['key']:r['p'] for r in rows if r['accepted']} for rows in waves]
    keys=sorted(set.intersection(*(set(d) for d in by)))
    return dict(n=len(keys),scores=[distribution([d[k] for k in keys]) for d in by])


def joint_bootstrap(a,b,reps,seed=49163):
    """Paired rows, including tied ranks. Keep memory bounded."""
    rng=np.random.default_rng(seed)
    rank=[]
    bias=[]
    for i in range(0,reps,128):
        indices=rng.integers(len(a),size=(min(128,reps-i),len(a)))
        v,w=a[indices],b[indices]
        bias.extend((v-w).mean(axis=1))
        u,z=rankdata(v,axis=1),rankdata(w,axis=1)
        u-=u.mean(1,keepdims=True)
        z-=z.mean(1,keepdims=True)
        den=np.linalg.norm(u,axis=1)*np.linalg.norm(z,axis=1)
        use=den>0
        rank.extend((u*z).sum(axis=1)[use]/den[use])
    return dict(bias_ci=np.quantile(bias,[.025,.975]).tolist(),rank_draws=len(rank),
                rho_ci=np.quantile(rank,[.025,.975]).tolist() if len(rank)>=.95*reps else None)


def agreement(a,b,reps=0):
    """Application minus comparison. Population moments for Lin's coefficient."""
    a,b=np.asarray(a,'d'),np.asarray(b,'d')
    require(a.ndim==1 and a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.min(a,initial=0)>=0 and np.min(b,initial=0)>=0,'Invalid anatomical volumes')
    result=dict(n=len(a),zeros=[int(np.count_nonzero(x==0)) for x in (a,b)])
    if len(a)<2:
        return result
    d=a-b
    bias=float(d.mean())
    sd=float(d.std(ddof=1))
    denom=a.var()+b.var()+(a.mean()-b.mean())**2
    ccc=float(2*np.mean((a-a.mean())*(b-b.mean()))/denom) if denom>0 else None
    use=b>0
    result.update(rho=signed_rank(a,b),bias=bias,limits=[bias-1.96*sd,bias+1.96*sd],
                  ccc=ccc,median_are=float(np.median(abs(d[use])/b[use])) if use.any() else None,
                  means=[float(a.mean()),float(b.mean())])
    if reps:
        result.update(joint_bootstrap(a,b,reps))
    return result


def morphology(rows,regions,reps=0):
    unique(rows)
    keep=[r for r in rows if r['accepted'] and 'structural' in r['measures']]
    tables={}
    for name in regions:
        a=np.array([r['regions'][name] for r in keep],'d').reshape(-1,2)
        b=np.array([r['measures']['structural'][name] for r in keep],'d').reshape(-1,2)
        tables[name]=dict(bilateral=agreement(a.sum(1),b.sum(1),reps),
                          left=agreement(a[:,0],b[:,0]),right=agreement(a[:,1],b[:,1]),
                          lateralization=signed_rank(a[:,0]-a[:,1],b[:,0]-b[:,1]))
    return dict(n=len(keep),regions=tables)
