"""WHV-L17. Verify a full-only flag using exact moments of binary32 arrays."""
from __future__ import annotations

from math import prod

import numpy as np

from cortex.study.prepare import require


# For nonzero binary32, frexp returns exponents in [-148,128] and at most
# 24 significant bits. A common multiplier 2**172 yields integer samples.
SHIFT = 172
CHUNK = 1 << 20
RADIX = 1 << 24


def partition(x):
    coeff,power=np.frexp(x)
    m=np.ldexp(coeff,24).astype(np.int64)
    e=power+SHIFT-24
    require(np.max(abs(m))<RADIX and 0<=e.min() and e.max()<=276,'Outside binary32 range')
    return m,e


def exact_sum(v,exponents):
    """Each weighted bin is an integer of magnitude <2**44, exactly representable."""
    require(0<len(v)<=CHUNK and v.shape==exponents.shape and v.ndim==1 and
            v.dtype==np.int64 and np.max(abs(v))<RADIX,'Unexpected partial sum')
    bins=np.bincount(exponents,weights=v)
    return sum(int(bins[i]) << int(i) for i in np.flatnonzero(bins))


def product_sum(v,exponents):
    # A 48-bit product of two signed mantissas fits int64. Use Euclidean
    # division so the upper limb can be negative. No floating-point products.
    return (exact_sum(v >> 24,exponents) << 24) + exact_sum(v & (RADIX-1),exponents)


def moments(a,b):
    require(a.shape==b.shape and a.size and a.dtype==b.dtype==np.float32 and
            np.isfinite(a).all() and np.isfinite(b).all(),'Expected matching finite binary32 signals')
    a,b=a.ravel(),b.ravel()
    x=y=xx=xy=yy=0
    for i in range(0,len(a),CHUNK):
        u,e=partition(a[i:i+CHUNK])
        v,f=partition(b[i:i+CHUNK])
        x+=exact_sum(u,e)
        y+=exact_sum(v,f)
        xx+=product_sum(u*u,e+e)
        xy+=product_sum(u*v,e+f)
        yy+=product_sum(v*v,f+f)
    return int(a.size),x,y,xx,xy,yy


def exceeds(stats):
    n,x,y,xx,xy,yy=stats
    require(all(type(v) is int for v in stats) and n>1,'Expected exact totals')
    aa=n*xx-x*x
    ab=n*xy-x*y
    bb=n*yy-y*y
    require(aa>0 and bb>0 and ab**2<=aa*bb,'Degenerate moments')
    return 1_000_000*ab**2 >= 998_001*aa*bb


def extent(x):
    keep=x!=x[0,0,0]
    bounds=[]
    for axis in range(3):
        where=np.nonzero(np.moveaxis(keep,axis,0).reshape(x.shape[axis],-1).any(1))[0]
        require(len(where),'Constant signal')
        bounds.append(slice(int(where[0]),int(where[-1])+1))
    return tuple(bounds)


def verify(a,b,x,y):
    """Explain the threshold crossing by the common margin, without alignment."""
    require(a.ndim==3 and a.shape==b.shape and a[0,0,0]==b[0,0,0],'Different outer values')
    box=extent(a)
    require(box==extent(b) and np.array_equal(a[box],x) and np.array_equal(b[box],y)
            and prod(x.shape)<a.size,'No shared constant margin')
    full=moments(a,b)
    inside=moments(x,y)
    pad=full[0]-inside[0]
    c=int(float(a[0,0,0])*(1<<SHIFT))
    tail=(pad,pad*c,pad*c,pad*c*c,pad*c*c,pad*c*c)
    require(all(z==u+v for z,u,v in zip(full,inside,tail,strict=True)) and
            exceeds(full) and not exceeds(inside),'Margin explanation did not reproduce')
    return dict(checked=True,full=True,trimmed=False)


def recorded(item,flag,second,skip=32):
    """Link both numerical measurements to the already recorded direct comparisons."""
    expected=[v+skip for v in flag['pair']]
    for name in ('full','trimmed'):
        matches=[d for d in second['passes'][name]['exact'] if d['pair']==expected]
        measurement=item[name]
        if measurement is None:
            require(name=='trimmed' and not matches and name not in flag['views'],
                    'A measured view cannot be marked missing')
        else:
            require(len(matches)==1 and all(measurement[k]==matches[0][k]
                    for k in ('total','equal','distance','correlation')) and
                    (0<=measurement['distance']<=.002)==(name in flag['views']) and
                    abs(measurement['distance']-.002)>1.e-10 and 0<=measurement['distance']<=2.,
                    'Stored pair evidence or classification differs')
    special=item['trimmed'] is not None and 'trimmed' not in flag['views']
    require(item['margin']==(dict(checked=True,full=True,trimmed=False) if special else None),
            'Common margins require exact confirmation')
