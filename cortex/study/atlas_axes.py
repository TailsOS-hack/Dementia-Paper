"""Independent HDF5 checks for the specific digest-pinned MINC2 atlas release.

No general-purpose MINC or clinical import. Decode in storage order, without
asking ITK for the dimension order, step, direction, origin or intensity scale.
"""
from __future__ import annotations
import numpy as np
from cortex.study.prepare import require

AXES=('xspace','yspace','zspace')


def header(dimensions,allow_legacy):
    orient=[]
    start=[]
    step=[]
    size=[]
    defaults=legacy=0
    for axis,name in enumerate(AXES):
        plane=dimensions[name]
        a=plane.attrs
        require(plane.ndim==0 and a['units']==b'mm' and a['alignment']==b'centre',
                'Unexpected coordinates or units')
        if a['spacing']!=b'regular__':
            # One pinned set uses "zspace" in all three scalar variables.
            # Also require agreement with the complete matching T1 grid.
            require(allow_legacy and a['spacing']==b'zspace','Unknown MINC spacing')
            legacy+=1
        if 'direction_cosines' in a:
            vec=a['direction_cosines']
        else:
            vec=np.eye(3)[axis]
            defaults+=1
        orient.append(vec)
        start.append(a['start'])
        step.append(a['step'])
        size.append(int(a['length']))
    require(defaults in (0,3) and legacy in (0,3) and
            np.allclose(orient,np.eye(3),atol=1e-8,rtol=0) and
            np.allclose(step,.3,atol=1e-8,rtol=0) and np.isfinite(start).all(),
            'Unknown or inconsistent MINC axes')
    matrix=np.eye(4)
    matrix[:3,:3]=(np.array(orient).T*step)[::-1,::-1]
    matrix[:3,3]=(np.asarray(orient).T@start)[::-1]
    return tuple(size[::-1]),matrix,bool(defaults),bool(legacy)


def compare(source,observed,order,lower,upper,t1):
    """Every voxel. Observed is in canonical z,y,x array order."""
    require(len(order)==3 and set(order)==set(AXES),'Missing spatial axis')
    values=observed.transpose(tuple(2-AXES.index(k) for k in order))
    require(values.shape==source.shape,'Inconsistent dimension order')
    a,b=source.attrs['valid_range']
    lo=np.asarray(lower[()],float)
    hi=np.asarray(upper[()],float)
    require(np.isfinite([a,b]).all() and b>a and np.isfinite(lo).all() and
            np.isfinite(hi).all() and lo.shape==hi.shape and (lo<=hi).all(),
            'Invalid intensity scale')
    if t1:
        require(values.dtype==np.float32 and source.dtype.kind=='i' and
                lo.shape==(len(source),) and
                all(key.attrs['dimorder'].decode()==order[0] for key in (lower,upper)),
                'Invalid T1 scaling axis')
    else:
        require(lo.ndim==0 and lo==a and hi==b and source.dtype.kind=='u' and
                values.dtype.kind=='u','Scaled or continuous labels')
    largest=0.
    for i in range(0,len(source),8):
        s=slice(i,i+8)
        raw=source[s]
        require(raw.min()>=a and raw.max()<=b,'Voxel outside MINC range')
        if t1:
            target=raw.astype(float)
            target-=a
            target*=(hi[s]-lo[s])[:,None,None]/(b-a)
            target+=lo[s,None,None]
            target-=values[s]
            error=float(np.max(np.abs(target)))
            require(np.isfinite(error),'Nonfinite decoded T1 value')
            largest=max(largest,error)
        else:
            require(np.array_equal(values[s],raw),'Reference labels changed')
    span=float(hi.max()-lo.min())
    require(span>0 and largest<=1e-6*span,'Incorrect T1 intensity scaling')
    return largest/span


def audit(path,observed,matrix,t1):
    import h5py
    with h5py.File(path,'r') as f:
        g=f['minc-2.0']
        shape,frame,default,legacy=header(g['dimensions'],not t1)
        require(shape==observed.shape and np.allclose(frame,matrix,rtol=0,atol=1e-7),
                'Raw MINC coordinates disagree with reader')
        group=g['image/0']
        data=group['image']
        order=data.attrs['dimorder'].decode().split(',')
        require(data.attrs['complete']==b'true_','Incomplete source')
        ratio=compare(data,observed,order,group['image-min'],group['image-max'],t1)
        return dict(shape=list(shape),frame=frame.tolist(),order=order,default=default,
                    legacy=legacy,voxels=int(observed.size),error=ratio,verified=True)


def crosscheck(entries):
    """Check label frame against the corresponding T1, allowing a different extent."""
    require(len(entries)==20,'Expected 20 verified MINC files')
    for i,entry in enumerate(entries[5:]):
        base=entries[i%5]
        if entry['legacy']:
            require(i>=10 and entry['shape']==base['shape'] and
                    np.allclose(entry['frame'],base['frame'],rtol=0,atol=1e-7),
                    'Legacy spacing needs a matching T1 reference')
        a,b=np.asarray(entry['frame']),np.asarray(base['frame'])
        delta=np.linalg.solve(b,a)
        # The only larger grids in this release extend the inferior end.
        extra=np.array(entry['shape'])-base['shape']
        require(np.all(extra>=0) and np.all(extra[1:]==0) and
                np.allclose(delta[:3,:3],np.eye(3),rtol=0,atol=1e-7) and
                np.allclose(delta[:3,3],-extra,rtol=0,atol=1e-5),
                'Atlas grid offset is inconsistent with the T1 extent')
