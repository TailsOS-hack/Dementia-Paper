"""Deterministic full-volume anatomical readouts in WHV-P6.

Fit with bound-constrained L-BFGS, then independently solve the convex problem
by Newton steps on candidate active sets. No model selection or data access.
"""
from __future__ import annotations

from itertools import combinations
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cortex.study.prepare import require

ARMS=('P','Q','R')
NAMES=('hippocampus','amygdala','cortex','lateral_ventricle','temporal_ratio')
FITS=('clean','ramp','smooth','turn','nod')


def terms(x):
    """Reduce the entire occupied grid without selecting a slice or cropping."""
    require(x.shape==(10,64,64,64) and x.dtype==np.float32 and np.isfinite(x).all()
            and x[1:].min()>=-1.e-6 and x[1:].max()<=1.00001,'Invalid full-volume input')
    size=x[1].sum(dtype='d')
    require(size>.01*x[1].size,'Insufficient tissue for directional readout')
    ratios=x[2:].sum((1,2,3),dtype='d')/size
    require(np.all((ratios>=-1e-8)&(ratios<=1.+1e-6)) and
            ratios.sum()<=1.+1e-6,'Invalid tissue fractions')
    cortex,_,lateral,hip,horn,amygdala,_,_=ratios
    return np.array([-hip,-amygdala,-cortex,lateral,horn/max(1e-6,hip+horn)],dtype='d')


def transform(features,centre,spread):
    x=np.asarray(features,dtype='d')
    c=np.asarray(centre,dtype='d')
    s=np.asarray(spread,dtype='d')
    require(c.shape==s.shape==(5,) and x.shape[-1]==5 and np.isfinite(c).all() and
            np.isfinite(s).all() and np.all(s>=.0001),'Invalid scaling')
    return 2*np.tanh((x-c)/s/2)


def design(features,y,arm):
    x=np.asarray(features,dtype='d')
    y=np.asarray(y,dtype='d')
    require(arm in ARMS and y.ndim==1 and set(y)=={0.,1.} and
            x.shape==(len(y),len(FITS),5) and np.isfinite(x[:,0]).all(),
            'Missing class, wrong dimensions or invalid original')
    valid=np.isfinite(x).all(2)
    require(np.all(valid|np.isnan(x).all(2)),'Incomplete or nonfinite training variant')
    if arm=='P':
        valid[:,1:]=False
    c=x[:,0].mean(0)
    s=np.maximum(x[:,0].std(0),.0001)
    z=transform(np.where(valid[:,:,None],x,0.),c,s)
    return z,valid,c,s


def prepare(z,valid,y,arm):
    n=len(y)
    count=valid.sum(1)
    i,j=np.where(valid)
    original=np.where(valid[:,1:])
    u,v=original
    rows=np.column_stack((np.ones(len(i)),z[i,j]))
    delta=z[u,v+1]-z[u,0]
    classes=np.bincount(y.astype(int),minlength=2)
    weight=n/(2*classes[y[i].astype(int)]*count[i])
    coeff=np.where(arm=='R',1./(count[u]-1),0.)
    require(abs(weight.sum()-n)<1e-10,'Inconsistent per-person loss weighting')
    return rows,y[i],weight,delta,coeff


def objective(theta,rows,y,weight,delta,coefficient):
    """Class-balanced loss plus slope ridge and a clean-to-variant quadratic."""
    scores=np.einsum('ij,j->i',rows,theta)
    loss=np.logaddexp(0.,scores)-y*scores
    change=np.einsum('ij,j->i',delta,theta[1:])
    value=np.sum(weight*loss)+.5*np.sum(theta[1:]**2)+.5*np.sum(coefficient*change**2)
    grad=np.einsum('ij,i->j',rows,(expit(scores)-y)*weight)
    grad[1:]+=theta[1:]+np.einsum('ij,i->j',delta,change*coefficient)
    return float(value),grad


def alternative(z,valid,y,arm):
    """Independently assemble the penalized Hessian and enumerate active constraints."""
    penalty=np.eye(6)
    penalty[0,0]=0.
    design=[]
    weights=[]
    for i,label in enumerate(y):
        use=np.flatnonzero(valid[i])
        group=(y==label).sum()
        for j in use:
            design.append(np.r_[1.,z[i,j]]*(1-2*label))
            weights.append(.5*len(y)/group/len(use))
            if arm=='R' and j:
                d=z[i,j]-z[i,0]
                penalty[1:,1:]+=np.outer(d,d)/(len(use)-1)
    x=np.asarray(design)
    w=np.asarray(weights)

    def step(t):
        pred=np.einsum('ij,j->i',x,t)
        p=expit(pred)
        extra=np.einsum('ij,j->i',penalty,t)
        obj=np.sum(w*np.logaddexp(0.,pred))+.5*np.sum(t*extra)
        g=np.einsum('ij,i->j',x,w*p)+extra
        h=np.einsum('ij,ik,i->jk',x,x,w*p*(1-p))+penalty
        return obj,g,h

    for size in range(6):
        for mask in combinations(range(1,6),size):
            allowed=np.array((0,)+mask)
            excluded=[k for k in range(1,6) if k not in mask]
            t=np.zeros(6)
            for _ in range(90):
                obj,g,h=step(t)
                if np.max(abs(g[allowed]))<5e-10:
                    break
                move=np.zeros(6)
                move[allowed]=np.linalg.solve(h[np.ix_(allowed,allowed)],-g[allowed])
                descent=np.sum(g*move)
                require(np.isfinite(descent) and descent<0,'Non-descending Newton step')
                fraction=1.
                while step(t+fraction*move)[0]>obj+.0001*fraction*descent+1e-13:
                    fraction*=.5
                    require(fraction>1e-10,'Line search failed')
                t+=fraction*move
            require(np.max(abs(g[allowed]))<5e-10,'Active-set verifier did not converge')
            if np.all(t[1:]>=-1e-9) and np.all(g[excluded]>=-1e-9):
                return t,float(obj)
    raise ValueError('No active set satisfies optimality conditions')


def train(x,y,arm):
    y=np.asarray(y,dtype='d')
    z,valid,c,s=design(x,y,arm)
    args=prepare(z,valid,y,arm)
    result=minimize(objective,np.zeros(6),args=args,jac=True,method='L-BFGS-B',
                    bounds=[(None,None)]+[(0,None)]*5,
                    options=dict(ftol=2.3e-15,gtol=1e-10,maxiter=2000,maxls=100))
    t=result.x
    require(result.success and np.isfinite(t).all() and np.all(t[1:]>=0),'Constrained fit failed')
    value,g=objective(t,*args)
    projected=g.copy()
    projected[1:]=np.where(t[1:]==0,np.minimum(0,g[1:]),g[1:])
    error=float(np.max(abs(projected)))
    ref,goal=alternative(z,valid,y,arm)
    agreement=float(np.max(abs(t-ref)))
    require(error<1e-6 and agreement<1e-6 and abs(value-goal)<1e-9,'Fit disagrees with active-set solution')
    return dict(arm=arm,n=len(y),views=valid.sum(0).tolist(),centre=c.tolist(),spread=s.tolist(),
                intercept=float(t[0]),coefficients=t[1:].tolist(),loss=value,iterations=int(result.nit),
                residual=error,coefficient_error=agreement,objective_error=abs(value-goal))


def predict(fit,x):
    z=transform(x,fit['centre'],fit['spread'])
    w=np.asarray(fit['coefficients'],dtype='d')
    require(fit['arm'] in ARMS and z.ndim==2 and np.isfinite(z).all() and w.shape==(5,) and
            np.isfinite(w).all() and np.all(w>=0) and np.isfinite(fit['intercept']),
            'Invalid input or fitted model')
    terms=z*w
    scores=fit['intercept']+terms.sum(1)
    check=np.einsum('ij,j->i',z,w)+fit['intercept']
    require(np.isfinite(scores).all() and np.max(abs(check-scores),initial=0.)<1e-12,
            'Logit components do not agree')
    return scores,terms
