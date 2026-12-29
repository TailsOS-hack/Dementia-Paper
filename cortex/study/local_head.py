"""WHV-L3. Weighted classification and age-weighted within-center ranking.

Each fit has its own centering, scaling, sample weights and pair construction.
The scoring function depends only on the final coefficients and image features.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cortex.study import center_sampling as split,local_profiles as fields
from cortex.study.prepare import require


DIMENSIONS=dict(Grid=5,Shape=37,Signal=61,Pair=61)
METHODS=tuple(DIMENSIONS)
PENALTY=np.repeat([2.5,16.,12.],[5,32,24])


def risk_pairs(y,centers,age,w):
    y,centers,age,w=map(np.asarray,(y,centers,age,w))
    n=len(y)
    require(y.shape==centers.shape==age.shape==w.shape==(n,) and
            set(y)=={0,1} and np.isfinite(age).all() and np.isfinite(w).all() and
            w.min()>0.,'Bad ranking data')
    same=centers[:,None]==centers[None,:]
    a,c=np.nonzero(same & (y[:,None]==1) & (y[None,:]==0))
    kernel=.05+.95*np.exp(-(age[a].astype('d')-age[c])**2/50.)
    weight=w[a]*w[c]*kernel
    for group in sorted(set(centers)):
        mask=centers==group
        ids=centers[a]==group
        require(ids.sum()==int(y[mask].sum())*int((1-y[mask]).sum()) and ids.any(),
                'Incomplete within-center pairing')
        weight[ids]*=w[mask].sum()/weight[ids].sum()
    require(np.isfinite(weight).all() and (weight>0.).all() and
            abs(weight.sum()-w.sum())<1.e-8,'Wrong pair weights')
    return a,c,weight


def marginal(n,pairs):
    a,c,v=pairs
    m=.5*(np.bincount(a,weights=v,minlength=n)+np.bincount(c,weights=v,minlength=n))
    require(m.shape==(n,) and np.min(m)>0. and abs(m.sum()-v.sum())<1.e-8,
            'Wrong marginal count')
    return m


def cost(b,x,y,w,penalty,pairs):
    logits=np.einsum('ij,j->i',x,b,optimize=False)
    alpha=1. if pairs is None else .5
    residual=alpha*w*(expit(logits)-y)
    obj=alpha*np.sum(w*(np.logaddexp(logits,0.)-y*logits))
    if pairs is not None:
        pos,neg,scale=pairs
        h=logits[neg]-logits[pos]
        obj+=.25*np.sum(scale*np.logaddexp(h,0.))
        r=.25*scale*expit(h)
        residual+=np.bincount(neg,weights=r,minlength=len(y))-np.bincount(pos,weights=r,minlength=len(y))
    obj+=.5*np.sum(penalty*b**2)
    g=np.einsum('ij,i->j',x,residual,optimize=False)+penalty*b
    return obj,g


def direct(b,x,y,w,penalty,pairs):
    """Independent expanded pair design with a signed margin for every row."""
    u=x*(1.-2.*y)[:,None]
    v=w.copy()
    if pairs is not None:
        a,c,q=pairs
        u=np.concatenate([u,x[c]-x[a]],axis=0)
        v=np.r_[.5*w,.25*q]
    z=(u*b).sum(axis=1)
    g=(u*(v*expit(z))[:,None]).sum(axis=0)+penalty*b
    value=(v*np.logaddexp(0.,z)).sum()+.5*(penalty*b*b).sum()
    return value,g


def certificate(b,g,penalty):
    """Tangent to convex losses and exact quadratic give a global lower bound."""
    require(b.shape==g.shape==penalty.shape and np.all(penalty>0.) and
            len(b)>=6 and np.isfinite(g).all() and (b[:5]>=0.).all(),'Invalid convex candidate')
    step=-g/penalty
    step[:5]=np.maximum(step[:5],-b[:5])
    gap=float(np.sum(-step*g-.5*penalty*step**2))
    proj=g.copy()
    proj[:5]=np.minimum(g[:5],b[:5])
    return gap,float(np.max(np.abs(proj)))


def solve(features,y,w,kind,pairs):
    n=len(y)
    require(kind in METHODS and features.shape==(n,DIMENSIONS[kind]) and set(y)=={0,1} and
            np.isfinite(features).all() and w.shape==y.shape==(n,) and
            np.isfinite(w).all() and min(w)>0. and (kind=='Pair')==(pairs is not None),
            'Invalid classifier design')
    model=dict(kind=kind,mean=features.mean(0).tolist(),
               spread=np.maximum(features.std(0),.0001).tolist())
    x=np.column_stack((fields.transform(features,model),np.ones(n)))
    penalty=np.r_[PENALTY[:x.shape[1]-1],.01]
    params=x,y,w,penalty,pairs
    # A fixed diagonal scaling helps the intercept, scales and tissue blocks.
    factor=np.sqrt(penalty+.25*np.sum(w[:,None]*x*x,axis=0))

    def scaled(d):
        value,g=cost(d/factor,*params)
        return float(value),g/factor

    bounds=[(0.,None)]*5+[(None,None)]*(len(factor)-5)
    result=minimize(scaled,np.zeros(len(penalty)),jac=True,bounds=bounds,method='L-BFGS-B',
                    options=dict(gtol=1.e-10,ftol=2.e-15,maxiter=2500,maxls=70,maxcor=20))
    b=result.x/factor
    value,g=cost(b,*params)
    alt,dg=direct(b,*params)
    gap,proj=certificate(b,g,penalty)
    require(result.success and np.isfinite(b).all() and np.isfinite(alt) and
            abs(value-alt)<1.e-8 and np.max(np.abs(g-dg))<1.e-8 and
            gap<1.e-8 and proj<.0001,'Convex model did not pass verification')
    model.update(coef=b.tolist(),loss=float(value),gap=gap,projected=proj,
                 comparison=float(np.max(np.abs(g-dg))))
    if kind=='Grid':
        check=split.fit(features,y,w,'J')
        diff=float(np.max(np.abs(b-check['coef'])))
        require(diff<1.e-5 and abs(check['objective']-value)<1.e-8,'Regional comparison differs')
        model.update(independent=diff)
    return model


def fit(records,features,mask):
    which=split.partition(records,mask)
    x=np.stack([features[i] for i in which])
    require(x.shape==(len(which),fields.WIDTH),'Bad training profiles')
    y,center,age=split.parameters(records,which)
    w=split.weight(y,center,age,True)
    pairs=risk_pairs(y,center,age,w)
    m=marginal(len(y),pairs)
    for group in set(center):
        present=center==group
        for j in (0,1):
            require(abs(m[present&(y==j)].sum()-.5*w[present].sum())<1.e-9,
                    'Inconsistent class weighting')
    result={k:solve(x[:,:d],y,w,k,pairs if k=='Pair' else None) for k,d in DIMENSIONS.items()}
    return dict(models=result,mask=mask,indices=which.tolist(),pairs=len(pairs[0]),
                effective=split.effective(w),pair_effective=split.effective(m))


def predict(features,block):
    require(features.ndim==2 and features.shape[1]==fields.WIDTH and
            set(block['models'])==set(METHODS) and np.isfinite(features).all(),'Bad profile design')
    result={}
    for name,width in DIMENSIONS.items():
        model=block['models'][name]
        require(model['kind']==name and len(model['coef'])==width+1,'Wrong prediction model')
        result[name]=fields.logits(features[:,:width],model)
    return result
