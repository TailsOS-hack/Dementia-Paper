"""WHV-P3/P4. Independent, small-sample ranking checks on fixed scores.

Enumerate largest matchings by control after checking maximum cardinality with
a sparse bipartite graph algorithm. No subject graph or logits are exported.
"""
from __future__ import annotations

from itertools import islice

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.special import expit

from cortex.study.prepare import require


def orders(a,b):
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            'Invalid paired values')
    return (a>b).astype('d')+.5*(a==b)


def newton(x,y):
    """Penalized control via full Hessian and backtracking, intercept last."""
    n,p=x.shape
    require(n==len(y) and p>0 and set(y)=={0,1} and np.isfinite(x).all(),
            'Bad control design')
    u=np.column_stack([x,np.ones(n)])
    d=np.r_[np.full(p,max(2.,p/2.)),.01]
    b=np.zeros(p+1)
    def evaluate(z):
        eta=np.sum(u*z,axis=1)
        loss=np.logaddexp(0.,eta*(1-2*y)).sum()+.5*(d*z**2).sum()
        return loss,expit(eta)
    for _ in range(80):
        base,prob=evaluate(b)
        g=np.sum((prob-y)[:,None]*u,axis=0)+d*b
        if abs(g).max()<1.e-10:
            break
        t=prob*(1.-prob)
        hess=np.einsum('ni,n,nj->ij',u,t,u,optimize=False)+np.diag(d)
        update=solve(hess,g,assume_a='pos')
        improvement=np.sum(update*g)
        require(improvement>=0. and np.isfinite(update).all(),'Invalid Newton step')
        for level in range(36):
            factor=2.**(-level)
            candidate=b-factor*update
            if evaluate(candidate)[0]<=base-.0001*factor*improvement+1.e-13:
                b=candidate
                break
        else:
            raise ValueError('Newton line search failed')
    else:
        raise ValueError('Newton control did not converge')
    require(abs(g).max()<1.e-10 and np.isfinite(b).all(),'Newton precision failure')
    return b


def margins(x,y,pos,neg):
    train=np.delete(np.arange(len(x)),[pos,neg])
    require(y[pos]==1 and y[neg]==0 and len(set(train))==len(y)-2,
            'Control group leakage')
    mean=x[train].sum(0)/len(train)
    deviation=x-mean
    spread=np.sqrt(np.sum(deviation[train]**2,axis=0)/len(train))
    scaled=deviation/np.where(spread<1.e-8,1.,spread)
    beta=newton(scaled[train],y[train])
    z=(scaled[[pos,neg]]*beta[:-1]).sum(1)+beta[-1]
    return z


def control(x,y,pos,neg):
    z=margins(x,y,pos,neg)
    return float(orders(z[:1],z[1:])[0])


def valid_matrix(g,v):
    require(g.ndim==2 and v.ndim==3 and g.shape==v.shape[:2] and
            0<len(g)<=21 and 0<g.shape[1]<=11 and np.issubdtype(g.dtype,np.integer)
            and np.min(g)>=-1 and np.max(g)<=5 and
            np.isin(v[g>=0],[-1.,-.5,0.,.5,1.]).all(),'Bad matching matrix')


def enumerate_largest(g,v,limit=300_000):
    """Visit each distinct maximum by column recursion, without dynamic programming."""
    valid_matrix(g,v)
    keep=g>=0
    rows,cols=np.nonzero(keep)
    require(len(rows)>0,'Empty graph')
    maximum=int((maximum_bipartite_matching(csr_matrix(keep),perm_type='column')>=0).sum())
    costs=g[keep]
    values=(2*v[keep]).astype(np.int64)
    domains=[np.flatnonzero(cols==j).tolist() for j in sorted(set(cols))]
    domains.sort(key=len)
    def visit(j,used,path):
        need=maximum-len(path)
        if need==0:
            yield path
        elif need<=len(domains)-j:
            for i in domains[j]:
                k=int(rows[i])
                if k not in used:
                    yield from visit(j+1,used|{k},path+(i,))
            if need<len(domains)-j:
                yield from visit(j+1,used,path)
    groups=visit(0,set(),())
    n=0
    total=[]
    wide=[]
    while True:
        batch=list(islice(groups,2048))
        if not batch:break
        n+=len(batch)
        require(n<=limit,'Unexpected assignment count')
        x=np.asarray(batch,dtype=np.int64)
        require(x.shape==(len(batch),maximum) and
                np.all(np.diff(np.sort(rows[x],axis=1),axis=1)>0) and
                np.all(np.diff(np.sort(cols[x],axis=1),axis=1)>0),
                'Invalid maximum assignment')
        total.append(costs[x].sum(1))
        wide.append(values[x].sum(1))
    cost=np.concatenate(total)
    scores=np.concatenate(wide)
    def stats(data,small):
        return dict(size=maximum,assignments=len(data),minimum_distance=small,
                    low=(data.min(0)/(2*maximum)).tolist(),
                    high=(data.max(0)/(2*maximum)).tolist(),
                    mean=(data.sum(0)/(2*maximum*len(data))).tolist())
    return stats(scores,None),stats(scores[cost==cost.min()],int(cost.min()))


def crossed(g,v,n,seed):
    """Rebuild a sampled dense rectangle before checking individual edges."""
    valid_matrix(g,v)
    require(type(n)==int and n>0 and min(g.shape)>=2 and np.any(g>=0),'Insufficient comparisons')
    m,k=g.shape
    rng=np.random.Generator(np.random.PCG64(seed))
    r,c=[rng.integers(dim,size=(n,dim)) for dim in (m,k)]
    samples=[]
    use=(g>=0).ravel()
    table=np.where(g[...,None]>=0,v,0.).reshape(m*k,-1)
    # Unlike either original summation rule, use a histogram of flattened cell indices.
    for start in range(0,n,250):
        a=r[start:start+250]
        b=c[start:start+250]
        idx=(k*a[:,:,None]+b[:,None,:]).reshape(len(a),-1)
        w=np.stack([np.bincount(indices,minlength=m*k) for indices in idx])
        denom=w[:,use].sum(1)
        good=denom>0
        num=np.einsum('id,dc->ic',w[good],table,optimize=False)
        samples.append(num/denom[good,None])
    draws=np.vstack(samples)
    require(len(draws)>0 and np.isfinite(draws).all(),'No defined paired resample')
    lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
    return dict(estimate=table[use].mean(0).tolist(),low=lo.tolist(),high=hi.tolist(),
                draws=n,undefined=n-len(draws))


def omission(matrix):
    require(matrix.ndim==2 and np.isfinite(matrix).all() and min(matrix.shape)>1,
            'Invalid complete case-control matrix')
    means=[np.delete(matrix,i,axis=axis).mean() for axis in (0,1)
           for i in range(matrix.shape[axis])]
    return [float(min(means)),float(max(means))]
