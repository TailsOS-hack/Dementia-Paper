"""Utilities for prespecified WHV-X1 and WHV-R1. No class labels or model fitting."""
from __future__ import annotations
import itertools
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

EPS=1e-12


def summary(values,seed=4816,n=10000):
    """Mean of one summary per participant. The interval resamples people."""
    v=np.asarray([np.nan if x is None else x for x in values],dtype=float)
    if v.ndim!=1:
        raise ValueError('Expected one summary per participant')
    a=v[np.isfinite(v)]
    r=dict(n=len(a),missing=len(v)-len(a),mean=None,median=None,iqr=None,ci=None)
    if not len(a):
        return r
    r.update(mean=float(a.mean()),median=float(np.median(a)),iqr=np.quantile(a,[.25,.75]).tolist())
    if len(a)>=2:
        sims=np.random.default_rng(seed).choice(a,(n,len(a)),replace=True).mean(1)
        r['ci']=np.quantile(sims,[.025,.975]).tolist()
    return r


def median(values):
    a=[z for z in values if z is not None and np.isfinite(z)]
    return float(np.median(a)) if a else None


def signed_rank(x,y):
    if (not x.size or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.ptp(x)<=EPS or np.ptp(y)<=EPS):
        return None
    return float(spearmanr(x,y).statistic)


def top(x,q=.10):
    k=int(np.ceil(q*len(x)))
    if k<1 or np.count_nonzero(x>EPS)<k or np.ptp(x)<=EPS or not np.isfinite(x).all():
        return None
    # Deterministic, stable selection at the boundary.
    idx=np.argsort(-x,kind='stable')[:k]
    mask=np.zeros(len(x),dtype=bool)
    mask[idx]=True
    return mask


def dice(a,b):
    if a is None or b is None or not np.any(a) or not np.any(b):
        return None
    return float(2*np.count_nonzero(a&b)/(np.count_nonzero(a)+np.count_nonzero(b)))


def agreement(a,b,mask):
    """Rank signed maps on common tissue and count positive support failures separately."""
    if a.shape!=b.shape or mask.shape!=a.shape or mask.dtype!=bool:
        raise ValueError('Incompatible support')
    first,second=a[mask],b[mask]
    return dict(rank=signed_rank(first,second),dice=dice(top(first),top(second)))


def mass_profile(signed,mask):
    """Do not mask the attribution until after summing the entire positive mass."""
    pos=np.maximum(signed,0.)
    full=pos.sum(dtype='d')
    out=dict(positive=bool(full>EPS),flat=bool(np.ptp(pos[mask])<=EPS),outside=None,
             boundary=None,edge=None,inside_boundary_fraction=None,positive_fraction=None)
    if full>EPS:
        border=mask & ~ndi.binary_erosion(mask)
        edge=np.ones(mask.shape,dtype=bool)
        edge[1:-1,1:-1,1:-1]=False
        out.update(outside=float(pos[~mask].sum(dtype='d')/full),
                   boundary=float(pos[border].sum(dtype='d')/full),
                   edge=float(pos[edge].sum(dtype='d')/full),
                   inside_boundary_fraction=float(border.sum()/mask.sum()),
                   positive_fraction=float(np.mean(pos[mask]>EPS)))
    return out


def dominant(x):
    """Unmodeled intracranial tissue is a ninth compartment."""
    tissue=x[2:]
    other=np.maximum(x[1]-tissue.sum(0),0.)
    return np.concatenate([tissue,other[None]],axis=0)


def block_sum(a,side=4):
    z,y,x=a.shape[-3:]
    if min(z,y,x)<side or max(z%side,y%side,x%side):
        raise ValueError('Expected a grid divisible by block side')
    return a.reshape(*a.shape[:-3],z//side,side,y//side,side,x//side,side).sum((-5,-3,-1))


class Blocks:
    """Non-overlapping 4³ blocks. Match tissue, occupancy and block count."""
    side=4

    def __init__(self,x,cam):
        self.shape=cam.shape
        self.mass=block_sum(x[1]).ravel().astype('d')
        self.total=self.mass.sum()
        self.pool=np.flatnonzero(self.mass>0)
        if not len(self.pool) or self.total<=0:
            raise ValueError('Empty compartment map')
        self.weights=block_sum(np.maximum(cam,0)*x[1]).ravel()/np.maximum(self.mass,1e-20)
        self.tissue=block_sum(dominant(x)).argmax(0).ravel()
        self.order=self.pool[np.argsort(-self.weights[self.pool],kind='stable')]

    def highest(self,fraction):
        cumulative=np.cumsum(self.mass[self.order])/self.total
        k=int(np.argmin(abs(cumulative-fraction)))+1
        if k>len(self.pool)//2 or self.weights[self.order[k-1]]<=EPS:
            return None
        return self.order[:k]

    def fraction(self,ids):
        return float(self.mass[ids].sum()/self.total)

    def control(self,ids,rng,low=False):
        candidates=np.setdiff1d(self.pool,ids)
        if len(candidates)<len(ids):
            raise ValueError('Insufficient disjoint tissue for control')
        # Optimize simultaneous 1:1 matching. A compartment mismatch incurs
        # a 10-unit penalty, unequal occupied volume incurs up to one unit.
        category=self.tissue[ids,None]!=self.tissue[candidates]
        delta=abs(self.mass[ids,None]-self.mass[candidates])/self.side**3
        if low:
            w=self.weights[candidates]
            rank=np.argsort(np.argsort(w,kind='stable'),kind='stable')/len(w)
            priority=rank[None,:]
        else:
            priority=rng.random((len(ids),len(candidates)))
        cost=10.*category+delta+.25*priority
        i,j=linear_sum_assignment(cost)
        if not np.array_equal(i,np.arange(len(ids))):
            raise ValueError('Partial match')
        matched=candidates[j]
        return matched,dict(tissue_mismatch=float(category[i,j].mean()),
                             occupancy_mismatch=float(delta[i,j].mean()),
                             fraction=self.fraction(matched))

    def mask(self,ids):
        small=np.zeros(len(self.mass),dtype=bool)
        small[ids]=True
        m=small.reshape(*(v//4 for v in self.shape))
        return m.repeat(4,0).repeat(4,1).repeat(4,2)


def replacements(x):
    """Perturbation references on the common grid, fixed per scan."""
    blurred=ndi.gaussian_filter(x,(0,1.5,1.5,1.5),mode='constant',cval=0.)
    index=dominant(x).argmax(0)
    occupied=x[1]>0
    by_tissue=x.copy()
    for t in np.unique(index[occupied]):
        roi=occupied & (index==t)
        by_tissue[:,roi]=np.median(x[:,roi],axis=1)[:,None]
    return blurred,by_tissue


def patches(mask,size=8,stride=6):
    """Sliding cubic occlusion, including the final full window on each axis."""
    def anchors(d):
        if d<size:
            raise ValueError('Window too large')
        return sorted(set(range(0,d-size+1,stride))|{d-size})
    for p in itertools.product(*(anchors(d) for d in mask.shape)):
        sl=tuple(slice(i,i+size) for i in p)
        if mask[sl].sum()>=.2*size**3:
            yield sl


def translated(x,delta):
    return ndi.shift(x,(0,*delta),order=0,mode='constant',cval=0.,prefilter=False)


def rotate(x,degrees):
    return ndi.rotate(x,degrees,axes=(-2,-1),reshape=False,order=1,mode='constant',cval=0.,prefilter=False)


def perturbations(x,seed):
    """Each yield returns name, intervention and a fixed transform back to baseline."""
    no_change=lambda a:a
    occ=x[1]
    mask=occ>0
    rnd=np.random.default_rng(seed)
    # Normalize gain/contrast in fractional cells to avoid adding signal to air.
    z,y,w=np.ogrid[-1:1:x.shape[1]*1j,-1:1:x.shape[2]*1j,-1:1:x.shape[3]*1j]
    low=x[0].reshape(len(occ),occ.shape[1]//2,2,occ.shape[2]//2,2).mean((2,4))
    smooth=ndi.gaussian_filter(x[0],1.,mode='constant',cval=0.)
    for name,field in [
        ('noise',x[0]+rnd.normal(0,.04,occ.shape)*mask),
        ('gain',1.15*x[0]),('contrast',.8*x[0]+.1*occ),
        ('bias',x[0]*(1+.18*(.45*z+.30*y+.25*w))),
        ('blur',smooth),('motion',.75*x[0]+.25*translated(x[:1],(0,0,2))[0]),
        ('resolution',ndi.zoom(low,(1,2,2),order=1,grid_mode=True,mode='nearest'))]:
        modified=x.copy()
        modified[0]=field
        yield name,modified,no_change
    moved=translated(x,(0,0,1))
    yield 'translation',moved,lambda v:ndi.shift(v,(0,0,-1),order=0,mode='constant',cval=0.)
    yield 'rotation',rotate(x,3),lambda v:rotate(v,-3)
    for name,grow in [('erosion',False),('dilation',True)]:
        if not grow:
            reduced=x*ndi.binary_erosion(mask)[None]
            yield name,reduced,no_change
        else:
            dilated=x.copy()
            ring=ndi.binary_dilation(mask)&~mask
            ix=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
            dilated[:,ring]=x[(slice(None),)+tuple(i[ring] for i in ix)]
            yield name,dilated,no_change
