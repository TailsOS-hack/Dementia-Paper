"""WHV-P4. Sum and bound paired rankings over distinct, disjoint matchings."""
from __future__ import annotations
from functools import lru_cache

import numpy as np

from cortex.study.prepare import require


def metadata(rows):
    """Return a case-by-control grid. Entry -1 disallows a pair."""
    require(len(rows)>=2 and all(r['split']=='train' and r['y'] in (0,1) and
            r['code'] in ('1','2') and type(r['age']) in (int,float)
            and np.isfinite(r['age']) and 18<=r['age']<=120 and
            int(r['age'])==r['age'] for r in rows),'Unreviewed training metadata')
    labels = np.array([r['y'] for r in rows])
    idx = tuple(np.flatnonzero(labels==k) for k in (1,0))
    require(min(map(len,idx))>0,'Both classes required')
    age = np.array([int(r['age']) for r in rows])
    code = np.array([r['code'] for r in rows])
    a,b = idx
    gap = np.abs(age[a,None]-age[None,b])
    return idx,np.where((code[a,None]==code[None,b]) & (gap<=5),gap,-1)


def bounds(gap,values,minimize_age):
    """Each row is dropped or paired with one unused column. Optimize before scoring.

    Primary objective is maximum cardinality. Optional secondary objective
    minimizes the sum of absolute age differences. Retain *every* optimum.
    A contrast supplied as its own channel is optimized on joint assignments.
    """
    g,z = np.asarray(gap),np.asarray(values,dtype=float)
    require(g.ndim==2 and 0<g.shape[0]<=24 and 0<g.shape[1]<=12 and
            np.issubdtype(g.dtype,np.integer) and g.min()>=-1 and g.max()<=5 and
            type(minimize_age) is bool and z.ndim==3 and z.shape[:2]==g.shape and
            z.shape[2]>0,'Invalid matching layout')
    valid = g>=0
    require(valid.any() and np.isin(z[valid],[-1.,-.5,0.,.5,1.]).all(),
            'Missing or invalid eligible vote')
    # Doubled concordances and paired differences are small exact integers.
    score = np.rint(2*np.where(valid[...,None],z,0.)).astype(np.int64)
    zero = np.zeros(z.shape[-1],dtype=np.int64)
    choices = [np.flatnonzero(v).tolist() for v in valid]

    @lru_cache(maxsize=None)
    def visit(i,used):
        if i==len(g):
            return (0,0),1,zero,zero,zero
        # Skip this row, or match it exactly once. Each assignment has one path.
        best,n,total,lo,hi = visit(i+1,used)
        for j in choices[i]:
            if used & (1<<j):
                continue
            (k,cost),count,s,a,b = visit(i+1,used | (1<<j))
            quality = (k+1,cost-(int(g[i,j]) if minimize_age else 0))
            if quality<best:
                continue
            v = score[i,j]
            if quality>best:
                best,n,total,lo,hi = quality,count,s+count*v,a+v,b+v
            else:
                n += count
                total = total+s+count*v
                lo,hi = np.minimum(lo,a+v),np.maximum(hi,b+v)
        return best,n,total,lo,hi

    (size,neg_cost),ways,total,low,high = visit(0,0)
    visit.cache_clear()
    require(size>0 and ways>=1 and (total>=ways*low).all() and (total<=ways*high).all(),
            'Invalid matching bounds')
    return dict(size=size,assignments=ways,minimum_distance=-neg_cost if minimize_age else None,
                low=(low/(2*size)).tolist(),mean=(total/(2*size*ways)).tolist(),
                high=(high/(2*size)).tolist())


def crossed(gap,values,draws=10000,seed=57044):
    """Cross resampled participants and divide by eligible multiplicity each time."""
    g,z = np.asarray(gap),np.asarray(values,dtype=float)
    require(g.ndim==2 and min(g.shape)>=2 and z.ndim==3 and z.shape[:2]==g.shape
            and z.shape[-1]>0 and type(draws) is int and draws>0,'Invalid sample')
    ok = g>=0
    require(np.issubdtype(g.dtype,np.integer) and g.min()>=-1 and g.max()<=5 and
            ok.any() and np.isin(z[ok],[-1.,-.5,0.,.5,1.]).all(),'Invalid paired scores')
    rng = np.random.default_rng(seed)
    a,b = [rng.integers(0,n,(draws,n)) for n in g.shape]
    # Multiplicities preserve repeated people without copying a dense 4D tensor.
    def frequencies(x):
        return (x[:,:,None]==np.arange(x.shape[1])).sum(1)
    weights = frequencies(a)[:,:,None]*frequencies(b)[:,None,:]
    weights = weights[:,ok]
    totals = weights.sum(1)
    keep = totals>0
    require(keep.any(),'No resamples retained')
    # Use integer vote counts. An optimized binary64 product on Apple silicon
    # raised arithmetic warnings even for a constant half-vote fixture.
    doubled = np.rint(2*z[ok]).astype(np.int64)
    count = weights[keep] @ doubled
    require((np.abs(count)<=2*totals[keep,None]).all(),'Invalid bootstrap counts')
    est = count/(2*totals[keep,None])
    return dict(estimate=z[ok].mean(0).tolist(),low=np.quantile(est,.025,axis=0).tolist(),
                high=np.quantile(est,.975,axis=0).tolist(),draws=draws,
                undefined=int((~keep).sum()))


def summarize(gap,votes,draws=10000):
    g = np.asarray(gap)
    require(g.ndim==2 and set(votes)=={'A','B','E','regional_only','spatial_only',
            'age_code','regional','age','mask','background','acquisition'},
            'Missing arm or invalid graph')
    arrays = {}
    for name,v in votes.items():
        v = np.asarray(v,dtype=float)
        require(v.shape==g.shape and np.isnan(v[g<0]).all()
                and np.isin(v[g>=0],[0.,.5,1.]).all(),'Incomplete matched comparison')
        arrays[name] = v
    for a,b in (('E','regional'),('E','regional_only'),('B','A'),('E','A'),('E','B')):
        arrays[a+'-'+b] = arrays[a]-arrays[b]
    keys = sorted(arrays)
    z = np.stack([arrays[k] for k in keys],axis=-1)
    groups = {}
    for d in (5,2,0):
        valid = (g>=0)&(g<=d)
        n_ad,n_cn = (int(valid.any(axis=i).sum()) for i in (1,0))
        require(min(n_ad,n_cn)>=5,'Insufficient people for this comparison')
        if d==0:
            require(all((arrays[k][valid]==.5).all() for k in ('age','age_code')),
                    'Exact demographic matches should tie')
        w = np.where(valid,g,-1)
        full,closest = bounds(w,z,False),bounds(w,z,True)
        require(full['size']==closest['size']>=5 and full['assignments']>=closest['assignments']
                and (np.array(full['low'])<=closest['low']).all()
                and (np.array(full['high'])>=closest['high']).all(),
                'Inconsistent optimal sets')
        groups[str(d)] = dict(pairs=int(valid.sum()),ad=n_ad,cn=n_cn,
                              all_pairs=crossed(w,z,draws),all_largest=full,closest=closest)
    return dict(columns=keys,groups=groups)
