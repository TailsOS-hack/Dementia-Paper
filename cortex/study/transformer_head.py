"""WHV-T2. Six fitted readouts with a check on constrained suboptimality."""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cortex.study import center_sampling as samples
from cortex.study.prepare import require


ARMS=('First','Mean','Random','Terms','Joint','Stable')
BLOCKS={'First':(0,),'Mean':(1,),'Random':(3,),'Terms':(),'Joint':(1,2),'Stable':(1,2)}
CONSTRAINED=('Terms','Joint','Stable')


def basis(tokens,terms,kind):
    require(kind in ARMS and tokens.ndim==3 and tokens.shape[1]==4 and tokens.shape[2]>0
            and terms.shape==(len(tokens),5) and np.isfinite(tokens).all() and np.isfinite(terms).all(),
            'Invalid contextual input')
    pieces=[terms] if kind in CONSTRAINED else []
    return np.column_stack(pieces+[tokens[:,i] for i in BLOCKS[kind]]).astype('d',copy=False)


def layout(kind,width):
    require(kind in ARMS and type(width)==int and width>0,'Invalid feature layout')
    k=5 if kind in CONSTRAINED else 0
    n=len(BLOCKS[kind])
    # Penalties are fixed by the original protocol, even in low-dimensional tests.
    penalty=np.r_[np.full(k,2.5),np.full(n*width,384.*n),.01]
    return k,penalty


def scale(x,nterms):
    require(x.ndim==2 and len(x)>0 and 0<=nterms<=x.shape[1] and np.isfinite(x).all(),
            'Invalid standardization input')
    spread=x.std(axis=0,dtype='d')
    spread[:nterms]=np.maximum(.0001,spread[:nterms])
    spread[nterms:]=np.where(spread[nterms:]<1.e-8,1.,spread[nterms:])
    return dict(mean=x.mean(axis=0,dtype='d').tolist(),spread=spread.tolist())


def design(x,model):
    means,sd=np.asarray(model['mean'],'d'),np.asarray(model['spread'],'d')
    require(x.ndim==2 and len(x)>0 and means.shape==sd.shape==(x.shape[1],) and
            np.isfinite(means).all() and np.isfinite(sd).all() and (sd>0).all() and np.isfinite(x).all(),
            'Invalid training standardization')
    return np.column_stack((2.*np.tanh((x-means)/(2.*sd)),np.ones(len(x))))


def product(x,beta):
    return np.einsum('ij,j->i',x,beta,optimize=False)


def transpose(x,w):
    return np.einsum('ij,i->j',x,w,optimize=False)


def differences(x,y,w,groups,stable):
    """Rows A satisfy half ||A b||² = n/8 times the mean squared contrast."""
    unique=sorted(set(groups))
    if not stable or len(unique)==1:
        return np.zeros((0,x.shape[1]),'d')
    rows=[]
    for label in (0,1):
        means={}
        for g in unique:
            mask=(y==label)&(groups==g)
            require(mask.any(),'Missing center and class cell')
            means[g]=transpose(x[mask],w[mask]/w[mask].sum())
        rows.extend(means[a]-means[b] for a,b in combinations(unique,2))
    a=np.array(rows,dtype='d')
    require(np.max(abs(a[:,-1]))<1.e-12,'Contrast intercept did not cancel')
    a[:,-1]=0.
    return math.sqrt(len(x)/(4.*len(a)))*a


def objective(b,x,y,w,penalty,a):
    z=product(x,b)
    change=product(a,b)
    loss=np.sum(w*np.logaddexp(0.,(1.-2.*y)*z))
    value=loss+.5*np.sum(penalty*b*b)+.5*np.sum(change**2)
    gradient=transpose(x,w*(expit(z)-y))+penalty*b+transpose(a,change)
    return float(value),gradient


def certificate(beta,x,y,w,penalty,a,k):
    """Recompute the gradient using direct sums and bound the objective gap.

    The tangent line minorizes the convex smooth terms. Add the exact diagonal
    quadratic penalty and minimize that lower bound separately in each feasible
    coordinate. Its decrease bounds the possible improvement on the objective.
    """
    require(np.isfinite(beta).all() and (beta[:k]>=0.).all() and np.all(penalty>0),
            'Infeasible proposed solution')
    v=(x*beta).sum(axis=1)
    d=(a*beta).sum(axis=1)
    residual=np.where(y==1,-expit(-v),expit(v))*w
    grad=(x*residual[:,None]).sum(axis=0)+penalty*beta+(a*d[:,None]).sum(axis=0)
    step=-grad/penalty
    step[:k]=np.maximum(-beta[:k],step[:k])
    gap=float(np.sum(-step*grad-.5*penalty*step**2))
    projected=grad.copy()
    projected[:k]=np.where(beta[:k]==0.,np.minimum(grad[:k],0.),grad[:k])
    return float(np.max(np.abs(projected))),gap


def optimize(x,y,w,penalty,a,k):
    # A diagonal change of coordinates only. Use the maximum possible logistic
    # curvature to avoid a poorly scaled intercept and token dimensions.
    stretch=1./np.sqrt(penalty+.25*transpose(np.square(x),w)+np.square(a).sum(0))

    def evaluate(theta):
        value,grad=objective(theta*stretch,x,y,w,penalty,a)
        return value,grad*stretch

    bounds=[(0.,None)]*k+[(None,None)]*(len(penalty)-k)
    result=minimize(evaluate,np.zeros_like(penalty),jac=True,method='L-BFGS-B',bounds=bounds,
                    options=dict(maxiter=1500,maxls=100,maxcor=15,ftol=1.e-15,gtol=1.e-10))
    beta=result.x*stretch
    value,_=objective(beta,x,y,w,penalty,a)
    error,gap=certificate(beta,x,y,w,penalty,a,k)
    require(result.success and np.isfinite(value) and error<1.e-4 and -1.e-12<=gap<1.e-8,
            'Readout did not reach the constrained optimum')
    return dict(coef=beta.tolist(),loss=value,gradient=error,gap=gap,iterations=int(result.nit))


def train(tokens,terms,kind,y,groups,w):
    y,w,groups=np.asarray(y,'d'),np.asarray(w,'d'),np.asarray(groups)
    require(y.shape==w.shape==groups.shape==(len(tokens),) and set(y)=={0,1} and
            np.isfinite(w).all() and np.min(w)>0 and abs(w.mean()-1.)<1.e-10 and
            all(set(y[groups==g])=={0,1} for g in set(groups)),'Invalid training sample')
    x=basis(tokens,terms,kind)
    width=tokens.shape[2]
    k,penalty=layout(kind,width)
    model=dict(kind=kind,width=width,**scale(x,k))
    mat=design(x,model)
    a=differences(mat,y,w,groups,kind=='Stable')
    return dict(**model,**optimize(mat,y,w,penalty,a,k))


def score(tokens,terms,model):
    kind=model['kind']
    width=model['width']
    k,penalty=layout(kind,width)
    x=design(basis(tokens,terms,kind),model)
    beta=np.asarray(model['coef'],'d')
    require(tokens.shape[2]==width and beta.shape==penalty.shape==(x.shape[1],) and
            np.isfinite(beta).all() and (beta[:k]>=0.).all(),'Wrong contextual readout')
    z=product(x,beta)
    require(np.isfinite(z).all(),'Invalid contextual score')
    return z


def fit_one(records,features,mask,kind):
    indices=samples.partition(records,mask)
    y,center,age=samples.parameters(records,indices)
    w=samples.weight(y,center,age,use_age=True)
    tokens=np.stack([features[i] for i in indices])
    terms=samples.shape_terms([records[i]['ratios'] for i in indices])
    fit=train(tokens,terms,kind,y,center,w)
    return dict(mask=mask,indices=indices.tolist(),effective=samples.effective(w),model=fit)
