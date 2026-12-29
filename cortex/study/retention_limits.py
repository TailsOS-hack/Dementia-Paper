"""Bounds on positive Grad-CAM mass with one reference shared over MRI scans.

Rows of the input contain the intercept, then each tissue's change toward
tissue-specific centering. The columns are positions in the fixed support.
Scale the coefficients by original positive mass and sampling weights first.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from cortex.study.prepare import require


CHANNELS = 8
WIDTH = 1e-6
GOAL = 2e-7


def validate(table):
    z = np.asarray(table,dtype=np.float64)
    require(z.ndim==2 and z.shape[0]==1+CHANNELS and z.shape[1]>0 and np.isfinite(z).all(),
            'Expected finite coefficients at one or more positions')
    return z


def cube(u,n=CHANNELS):
    w = np.asarray(u,dtype=np.float64)
    require(w.shape==(n,) and np.isfinite(w).all() and w.min()>=0. and w.max()<=1.,
            'Expected a feasible reference or dual weight')
    return w


def linear(z,w):
    """Position values before clipping. Preserves deterministic term order."""
    a = z[0].copy()
    for row,x in zip(z[1:],w,strict=True):
        a += row*x
    return a


def retained(z,w):
    return float(np.maximum(linear(validate(z),cube(w)),0.).sum(dtype='d'))


def individual(z):
    """Lower benchmark only. Different positions may use incompatible choices."""
    z = validate(z)
    return float(np.maximum(z[0]+np.minimum(0.,z[1:]).sum(0),0.).sum(dtype='d'))


def outside(x,side):
    with np.errstate(under='ignore'):
        r = np.nextafter(x,side)
    require(np.isfinite(r).all(),'Nonfinite interval operation')
    return r


def total(x,side):
    """Pairwise binary64 addition. Round outwards after every elementary sum."""
    z = np.asarray(x,dtype='d')
    require(z.ndim==1 and z.size and np.isfinite(z).all(),'Invalid terms')
    while len(z)>1:
        even = 2*(len(z)//2)
        r = outside(z[:even:2]+z[1:even:2],side)
        z = np.concatenate([r,z[-1:]]) if even<len(z) else r
    return float(z[0])


def enclose(table,w,q):
    """A solver-independent enclosure for the optimum of the supplied table.

    Any feasible q gives sum_i relu(t_i) >= sum_i q_i t_i. The minimum
    of the latter over the unit box is a lower bound. Evaluating the actual
    objective at w gives the upper bound. The stored weights need not solve
    any linear program exactly. No active-set tolerance enters this check.
    """
    z = validate(table)
    w = cube(w)
    q = cube(q,z.shape[1])
    plus,minus = np.inf,-np.inf
    with np.errstate(under='ignore',over='raise',invalid='raise'):
        tiny = np.finfo(np.float64).smallest_subnormal
        require(tiny>0. and outside(np.float64(0.),plus)==tiny and
                np.add(tiny,tiny)>tiny,'Subnormal support required')
        coefficients = np.array([total(outside(row*q,minus),minus) for row in z])
        coefficients[1:] = np.minimum(0.,coefficients[1:])
        lo = max(0.,total(coefficients,minus))
        field = z[0].copy()
        for row,x in zip(z[1:],w,strict=True):
            field = outside(field+outside(row*x,plus),plus)
        hi = total(np.maximum(0.,field),plus)
        require(np.isfinite([lo,hi]).all() and lo<=hi,'Inconsistent certificate')
        gap = float(outside(np.float64(hi)-np.float64(lo),plus))
    return dict(lower=lo,upper=hi,gap=gap)


def solve(table,limit=1000):
    """Use a small LP to propose references. Certify against all positions."""
    z = validate(table)
    require(isinstance(limit,int) and limit>0,'Invalid iteration limit')
    cuts,packed = [],[]
    best,w = np.inf,None
    def add(u):
        nonlocal best,w
        signed = linear(z,u)
        mask = signed>0.
        value = float(np.maximum(0.,signed).sum(dtype='d'))
        if value<best:
            best,w = value,u.copy()
        packed.append(np.packbits(mask))
        cuts.append(z.sum(1,where=mask,dtype='d'))

    for level in (0.,1.,.5):
        add(np.full(CHANNELS,level))
    for step in range(1,limit+1):
        lines = np.array(cuts)
        matrix = np.column_stack((lines[:,1:],-np.ones(len(lines))))
        fit = linprog(np.r_[np.zeros(CHANNELS),1.],A_ub=matrix,b_ub=-lines[:,0],
                      bounds=[(0.,1.)]*CHANNELS+[(0.,None)],method='highs-ds',
                      options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
        require(fit.success and np.isfinite(fit.x).all(),'No numerical candidate')
        mixture = np.maximum(0.,-fit.ineqlin.marginals)
        mixture /= max(1.,mixture.sum())
        require(mixture.shape==(len(lines),) and np.isfinite(mixture).all(),'Invalid cut mixture')
        c = np.sum(lines*mixture[:,None],axis=0)
        lower = max(0.,c[0]+np.minimum(0.,c[1:]).sum())
        add(np.clip(fit.x[:-1],0.,1.))
        if best-lower<=GOAL or step==limit:
            q = np.zeros(z.shape[1],dtype='d')
            for j in np.flatnonzero(mixture>0.):
                q += np.unpackbits(packed[j],count=q.size)*mixture[j]
            q = np.clip(q,0.,1.)
            record = enclose(z,w,q)
            require(record['gap']<=WIDTH,'Insufficient precision for retained mass')
            benchmark = individual(z)
            require(benchmark<=best+1e-10 and record['lower']-1e-10<=best<=record['upper']+1e-10,
                    'Contradictory retained mass')
            return dict(**record,achieved=best,individual=benchmark,iterations=step,choice=w.tolist())
    raise ValueError('Iteration limit reached')
