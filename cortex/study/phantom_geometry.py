"""Independent GDCM decoding and physical-coordinate checks for WHV-V5."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk

from cortex.study.prepare import require


@dataclass(repr=False)
class Plane:
    path: Path
    reader: object
    obj: object
    origin: np.ndarray
    normal: np.ndarray


def arrange(data,objects,folder):
    # Only original scanner phantom objects are staged. Never create a changed DICOM.
    planes=[]
    for i,obj in enumerate(objects):
        require(obj.frames==1,'Use independent frame decoding for enhanced acquisitions')
        file=Path(folder)/f'{i:04}.dcm'
        with file.open('xb') as stream:
            stream.write(data.read(obj.member))
        reader=sitk.ImageFileReader()
        reader.SetImageIO('GDCMImageIO')
        reader.SetFileName(str(file))
        reader.SetOutputPixelType(sitk.sitkFloat64)
        reader.ReadImageInformation()
        require(len(reader.GetSize())==3 and reader.GetSize()[2]==1,'Unsupported GDCM dimension')
        d=np.reshape(reader.GetDirection(),(3,3))
        vec=np.cross(d[:,0],d[:,1])
        require(np.linalg.norm(vec)>.999,'Unusable GDCM directions')
        planes.append(Plane(file,reader,obj,np.array(reader.GetOrigin()),vec))
    require(planes,'Empty independent series')
    normal=planes[0].normal
    ordered=sorted(planes,key=lambda x:float(np.dot(x.origin,normal)))
    return ordered


def residual(reference,values,padding):
    reference=reference.astype(float,copy=True)
    require(reference.shape==values.shape and np.isfinite(reference).all()
            and np.isfinite(values).all(),'Unexpected numeric array')
    if padding is not None:
        a,b=padding
        reference[(reference>=a)&(reference<=b)]=0
    delta=abs(reference-values)
    return int(np.sum(delta > .0001+.000002*abs(reference))),float(delta.max())


def corners(image,origin,frame,z):
    nx,ny,n=image.GetSize()
    require(n==1,'One scanner object per comparison')
    distances=[]
    for x,y in product((0,nx-1),(0,ny-1)):
        xx,yy,zz=np.asarray(image.TransformIndexToPhysicalPoint((x,y,0)))-origin
        predicted=(frame @ np.array([z,y,x,1.]))[:3]
        distances.append(float(np.linalg.norm(predicted-np.array((zz,-yy,-xx)))))
    require(np.isfinite(distances).all(),'Invalid physical coordinates')
    return distances


def compare(ordered,values,frame):
    require(len(ordered)==len(values) and frame.shape==(4,4),'Unexpected stack size')
    pixels=0
    largest=0.
    maximum=0.
    interior=0.
    for j,plane in enumerate(ordered):
        image=plane.reader.Execute()
        raw=sitk.GetArrayViewFromImage(image)[0]
        mismatch,largest_error=residual(raw,values[j],plane.obj.padding)
        pixels+=mismatch
        largest=max(largest,largest_error)
        ds=corners(image,ordered[0].origin,frame,j)
        if j==0 or j+1==len(ordered):
            maximum=max(maximum,max(ds))
        else:
            interior=max(interior,max(ds))
    return dict(voxels=int(values.size),disagreement=pixels,max_absolute=largest,
                max_corner_mm=maximum,max_intermediate_mm=interior)


def check(data,objects,folder,values,frame):
    with TemporaryDirectory(dir=folder,prefix='calibration-') as tmp:
        ordered=arrange(data,objects,tmp)
        metrics=compare(ordered,values,frame)
        return metrics,[v.obj for v in ordered]
