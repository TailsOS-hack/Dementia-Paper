"""WHV-L7. Combine strictly cross-fitted base outputs using center-class losses."""
from __future__ import annotations
from math import fsum, isfinite
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp

from cortex.study.prepare import require

MEMBERS=('B','E','V','J','Pair')
RULES=('Equal','Average','Guarded')
D=len(MEMBERS)
ANCHOR=np.r_[np.zeros(1),np.full(D,1./D)]
ANCHOR.setflags(write=False)
PENALTY=.05
TEMP=.10
GAP=1.e-8


def features(x):
    x=np.asarray(x,dtype='d')
    require(x.ndim==2 and x.shape[1]==D and np.isfinite(x).all(),'Bad base model outputs')
    return 2*np.tanh(x/2.)


def inputs(raw,outcomes,sites):
    x=features(raw)
    y=np.asarray(outcomes)
    group=np.asarray(sites)
    require(y.shape==group.shape==(len(x),) and set(y)=={0,1} and
            np.issubdtype(group.dtype,np.integer) and set(group)<={1,2,4} and
            2<=len(set(group))<=3,'Expected two or three complete groups')
    cells=np.array([(group==s)&(y==k) for s in sorted(set(group)) for k in (0,1)])
    sizes=cells.sum(1)
    require(np.all(sizes>=5) and np.all(cells.sum(0)==1),'Incomplete center or diagnosis')
    design=np.column_stack([np.ones(len(y)),x])
    return design*(1.-2.*y[:,None]),cells/sizes[:,None]


def evaluate(theta,z,cells,guarded):
    """Value and derivative of the convex smooth loss including the intercept."""
    eta=np.einsum('ij,j->i',z,theta)
    loss=np.einsum('ij,j->i',cells,np.logaddexp(0.,eta))
    if guarded:
        normal=logsumexp(loss/TEMP)
        weight=np.exp(loss/TEMP-normal)
        risk=TEMP*(normal-np.log(len(loss)))
    else:
        weight=np.full(len(loss),1./len(loss))
        risk=loss.mean()
    frac=np.einsum('i,ij->j',weight,cells)*expit(eta)
    residual=theta-ANCHOR
    value=risk+.5*PENALTY*np.dot(residual,residual)
    grad=np.einsum('i,ij->j',frac,z)+PENALTY*residual
    require(isfinite(value) and np.isfinite(grad).all(),'Nonfinite combined objective')
    return float(value),grad,loss,weight


def step(theta):
    """Euclidean projection to free intercept and a unit simplex in five weights."""
    x=np.asarray(theta,dtype='d')
    require(x.shape==(D+1,) and np.isfinite(x).all(),'Invalid search step')
    w=x[1:]-np.max(x[1:])
    v=np.sort(w)[::-1]
    cut=(np.cumsum(v)-1)/np.arange(1,D+1)
    index=np.flatnonzero(v>cut)[-1]
    out=np.maximum(w-cut[index],0.)
    return np.r_[x[0],out/out.sum()]


def valid(t):
    require(t.shape==(D+1,) and np.isfinite(t).all() and
            np.all(t[1:]>=0.) and abs(fsum(t[1:])-1.)<1.e-12,'Invalid stack weights')


def bound(t,grad):
    """Minimize the tangent lower bound on the simplex with intercept curvature."""
    valid(t)
    require(grad.shape==t.shape and np.isfinite(grad).all(),'Invalid gradient')
    return float(np.dot(t[1:],grad[1:]-grad[1:].min())+.5*grad[0]**2/PENALTY)


def optimize(z,cells,guarded):
    t=ANCHOR.copy()
    length=1.
    for iteration in range(1,20001):
        value,grad,_,_=evaluate(t,z,cells,guarded)
        gap=bound(t,grad)
        if gap<=1.e-10 and np.max(abs(t-step(t-grad)))<=2.e-9:
            return t,gap,iteration
        for _ in range(48):
            proposal=step(t-length*grad)
            dx=proposal-t
            nxt,g,_,_=evaluate(proposal,z,cells,guarded)
            if nxt<=value+.0001*np.dot(dx,grad)+1.e-15:
                break
            length*=.5
        else:
            raise ValueError('Line search failed')
        denom=np.dot(g-grad,dx)
        length=float(np.clip(np.dot(dx,dx)/denom,.002,20.)) if denom>0 else .1
        t=proposal
    raise ValueError('No certificate for ensemble solution')


def alternative(x,y,sites,guarded):
    """Separate implementation with unsigned outcomes, explicit cells and SLSQP."""
    groups=np.asarray(sites)
    label=np.asarray(y,dtype='d')
    data=4.*expit(np.asarray(x,dtype='d'))-2.
    design=np.column_stack([np.ones(len(label)),data])
    masks=[np.flatnonzero((groups==g)&(label==k)) for g in np.unique(groups) for k in (0,1)]

    def objective(theta):
        pred=(design*theta[None,:]).sum(1)
        row=np.logaddexp(0.,pred)-label*pred
        cell=np.array([row[m].mean() for m in masks])
        if guarded:
            peak=cell.max()
            v=np.exp((cell-peak)/TEMP)
            risk=peak+TEMP*np.log(v.mean())
            weights=v/v.sum()
        else:
            risk=fsum(cell)/len(masks)
            weights=np.ones(len(masks))/len(masks)
        directions=(expit(pred)-label)[:,None]*design
        gradient=sum(w*directions[m].mean(0) for w,m in zip(weights,masks,strict=True))
        d=theta-ANCHOR
        return risk+PENALTY*fsum(d*d)/2.,gradient+PENALTY*d

    sol=minimize(objective,ANCHOR.copy(),jac=True,method='SLSQP',
        constraints={'type':'eq','fun':lambda x:x[1:].sum()-1.,
                     'jac':lambda x:np.r_[0.,np.ones(D)]},
        bounds=[(None,None)]+[(0.,1.)]*D,options=dict(ftol=1.e-14,maxiter=2500))
    require(sol.success and isfinite(sol.fun) and np.isfinite(sol.x).all() and
            abs(sol.x[1:].sum()-1.)<1.e-10 and np.min(sol.x[1:])>=-1.e-12,
            'Second constrained optimization failed')
    return sol.x,float(sol.fun)


def fit(raw,y,sites,rule):
    require(rule in RULES,'Unknown ensemble rule')
    z,cells=inputs(raw,y,sites)
    guarded=rule=='Guarded'
    gap=iterations=distance=error=None
    if rule=='Equal':
        t=ANCHOR.copy()
    else:
        t,gap,iterations=optimize(z,cells,guarded)
        alt,reference=alternative(raw,y,sites,guarded)
        distance=float(np.max(abs(alt-t)))
        error=abs(evaluate(t,z,cells,guarded)[0]-reference)
        require(distance<=1.e-5 and error<=1.e-9 and gap<=GAP,'Ensemble fits do not agree')
    valid(t)
    val,grad,loss,coefs=evaluate(t,z,cells,guarded)
    if rule!='Equal':
        require(bound(t,grad)==gap and val<=evaluate(ANCHOR,z,cells,guarded)[0]+1.e-12,
                'Inconsistent solver certificate')
    return dict(rule=rule,intercept=float(t[0]),weights=t[1:].tolist(),members=list(MEMBERS),
                cells=loss.tolist(),influence=coefs.tolist(),penalized=val,
                iterations=iterations,gap=gap,coefficient_error=distance,objective_error=error)


def predict(fitted,raw):
    require(fitted['rule'] in RULES and fitted['members']==list(MEMBERS),'Incorrect ensemble order')
    t=np.array([fitted['intercept'],*fitted['weights']],dtype='d')
    valid(t)
    x=features(raw)
    components=x*t[1:]
    result=components.sum(1)+t[0]
    direct=np.einsum('ij,j->i',x,t[1:])+t[0]
    require(np.allclose(result,direct,rtol=0.,atol=1.e-13),'Ensemble logit did not reconstruct')
    return result,components
