"""WHV-E2 orientation fixtures. Build local in-memory images with fictional metadata."""
from __future__ import annotations

from collections import Counter
from io import BytesIO
from itertools import permutations,product
from zipfile import ZipFile,ZIP_STORED

import numpy as np
from pydicom.dataset import Dataset,FileMetaDataset
from pydicom.uid import (ExplicitVRLittleEndian,ImplicitVRLittleEndian,EnhancedMRImageStorage,
                         MRImageStorage,generate_uid)


def check(ok,message):
    if not ok:
        raise ValueError(message)


FORMATS=('explicit','implicit','enhanced','signed')
OFFSET=np.array([18.75,-37.125,43.5])


def rotations(axis):
    """Columns of a basis map stored across-plane, row and column steps into SAR."""
    check(type(axis)==int and axis in range(3),'Unknown physical axis')
    out=[]
    for axes in permutations(range(3)):
        if axes[0]!=axis:
            continue
        for signs in product((-1,1),repeat=3):
            q=np.eye(3,dtype=int)[:,axes]*np.array(signs)
            if np.linalg.det(q)>0:
                out.append(q)
    check(len(out)==8,'Incomplete proper signed permutations')
    return out


def schedule():
    jobs=[[(k,(i+3*k)%8,(i//8+i%8+k)%4) for k in range(3)] for i in range(32)]
    check(Counter(q for row in jobs for q in row)==Counter(product(range(3),range(8),range(4)))
          and all(len(set(q[2] for q in row))==3 for row in jobs),'Incomplete fixture design')
    return jobs


def orientation(basis):
    q=np.asarray(basis)
    check(q.shape==(3,3) and np.isin(q,[-1,0,1]).all() and
          np.array_equal(q.T @ q,np.eye(3)) and np.linalg.det(q)==1,'Improper orientation')
    return np.argmax(abs(q),axis=0),q.sum(0)


def index_map(basis,dimensions):
    orientation(basis)
    shape=np.asarray(dimensions)
    check(shape.shape==(3,) and (shape>=2).all(),'Incorrect fixture shape')
    frame=np.eye(4)
    frame[:3,:3]=basis
    frame[:3,3]=np.where(basis.sum(1)<0,shape-1,0)
    return frame


def reorder(x,basis):
    perm,sgn=orientation(basis)
    return np.flip(x.transpose(tuple(perm)),axis=tuple(np.flatnonzero(sgn<0)))


def item(**attrs):
    x=Dataset()
    for k,v in attrs.items():
        setattr(x,k,v)
    return x


def save(ds):
    stream=BytesIO()
    ds.save_as(stream,enforce_file_format=True)
    return stream.getvalue()


def plane_order(n,kind):
    check(type(kind)==int and kind in range(4) and n>=2,'Invalid fixture type or plane count')
    if kind in (1,2):
        return np.arange(n)[::-1]
    random=np.random.default_rng(1085+n).permutation(n)
    return random if not np.array_equal(random,np.arange(n)) else random[::-1]


def encode(data,basis,kind):
    """Use valid local directions and synthetic positions. Leave every pixel exact."""
    orientation(basis)
    check(data.ndim==3 and min(data.shape)>=2 and np.isfinite(data).all()
          and 0<=np.min(data)<np.max(data)<=65535,'Unusable unsigned fixture')
    native=reorder(data,basis)
    n,h,w=native.shape
    order=plane_order(n,kind)
    signed=kind==3
    shift=32768 if signed else 0
    pix=(native.astype('i4')-shift).astype('<i2' if signed else '<u2')
    check(np.array_equal(pix.astype('i4')+shift,native),'Not an exact 16-bit sample')
    # LPS coordinates. Index step 2 advances a column. Index step 1 advances a row.
    axis=(np.array([-1,-1,1])[:,None]*basis[::-1])
    row,col=axis[:,2],axis[:,1]
    check(np.array_equal(np.cross(row,col),axis[:,0]),'Orientation handedness error')
    cosines=np.r_[row,col].astype(float).tolist()
    origin=OFFSET+np.array([-1,-1,1])*index_map(basis,data.shape)[:3,3][::-1]
    positions=[(origin+int(i)*axis[:,0]).tolist() for i in order]
    ds=item(Modality='MR',MRAcquisitionType='3D',BodyPartExamined='HEAD',
            AcquisitionContrast='T1',ComplexImageComponent='MAGNITUDE',BurnedInAnnotation='NO',
            ImageType=['ORIGINAL','PRIMARY','M','ND'],SamplesPerPixel=1,
            PhotometricInterpretation='MONOCHROME2',Rows=h,Columns=w,PixelRepresentation=int(signed),
            BitsAllocated=16,BitsStored=16,HighBit=15,SOPClassUID=MRImageStorage if kind<2 else EnhancedMRImageStorage,
            SeriesInstanceUID=generate_uid(),StudyInstanceUID=generate_uid(),
            FrameOfReferenceUID=generate_uid())
    ds.file_meta=FileMetaDataset()
    ds.file_meta.TransferSyntaxUID=ImplicitVRLittleEndian if kind==1 else ExplicitVRLittleEndian
    if kind<2:
        ds.ImageOrientationPatient=cosines
        ds.PixelSpacing=[1.,1.]
        ds.SpacingBetweenSlices=1.
        ds.SliceThickness=1.
        memory=BytesIO()
        with ZipFile(memory,'w',ZIP_STORED) as archive:
            for j,i in enumerate(order):
                ds.SOPInstanceUID=generate_uid()
                ds.InstanceNumber=j+1
                ds.ImagePositionPatient=positions[j]
                ds.PixelData=pix[i].tobytes()
                archive.writestr(f'plane-{j:04}.dcm',save(ds))
        return memory.getvalue()
    ds.SOPInstanceUID=generate_uid()
    ds.NumberOfFrames=n
    ds.SharedFunctionalGroupsSequence=[item(
        PlaneOrientationSequence=[item(ImageOrientationPatient=cosines)],
        PixelMeasuresSequence=[item(PixelSpacing=[1.,1.],SliceThickness=1.,SpacingBetweenSlices=1.)])]
    fields=[]
    for loc in positions:
        field=item(PlanePositionSequence=[item(ImagePositionPatient=loc)])
        if signed:
            field.PixelValueTransformationSequence=[item(RescaleSlope=1.,RescaleIntercept=shift,
                                                          RescaleType='US')]
        fields.append(field)
    ds.PerFrameFunctionalGroupsSequence=fields
    ds.PixelData=pix[order].tobytes()
    return save(ds)


def verify_pixels(source,basis,raw,affine,meta):
    """The reader discards absolute translations. Check all retained coordinates."""
    check(np.array_equal(raw,reorder(source,basis)),'Decoded native data changed or misplaced')
    check(np.array_equal(affine[:3,:3],basis) and np.array_equal(affine[:,3],[0,0,0,1])
          and np.array_equal(affine[3],[0,0,0,1]),'Decoded frame does not match the orientation')
    check(meta['inspection']==[] and meta['sequence']=='T1' and meta['confirmed_3d'] and not meta['explicit_2d']
          and not meta['flat'] and not meta['oblique'] and
          (meta['slices'],meta['rows'],meta['columns'])==raw.shape and
          meta['source_spacing_mm']==[1.,1.,1.],'Geometry or sequence checks failed')


def verify_corners(source,basis,raw,transform):
    expected=index_map(basis,source.shape)
    check(np.array_equal(transform,expected),'Incorrect mapping to canonical coordinates')
    seen=set()
    for corner in product(*[(0,q-1) for q in raw.shape]):
        point=(transform @ np.r_[corner,1.])[:3]
        idx=tuple(point.astype(int))
        check(np.array_equal(point,idx) and all(i in (0,n-1) for i,n in zip(idx,source.shape))
              and raw[corner]==source[idx],'Corner moved')
        seen.add(idx)
    check(len(seen)==8,'A corner disappeared')


def independent_profile(gradient,mask,grid):
    """Build a separate physical pullback with dense interval matrices in mm.

    The reference image has unit-spaced, canonical, axis-aligned voxel centers.
    Each nonzero interval coefficient multiplies the fraction of a target voxel
    occupied by the source cell along the given axis.
    """
    check(gradient.ndim==3 and mask.ndim==3 and np.isfinite(gradient).all()
          and mask.dtype==np.bool_ and mask.any() and grid.shape==(4,4)
          and np.isfinite(grid).all() and np.array_equal(grid[3],[0,0,0,1])
          and np.array_equal(grid[:3,:3],np.diag(np.diag(grid[:3,:3])))
          and np.all(np.diag(grid[:3,:3])>0),'Wrong reference grid')
    z=gradient.astype('d')
    for j in range(3):
        n=mask.shape[j]
        d=grid[j,j]
        centers=(np.arange(gradient.shape[j])*d+grid[j,3])[None,:]
        original=np.arange(n)[:,None]
        ends=np.minimum(centers+d/2,original+.5)
        starts=np.maximum(centers-d/2,original-.5)
        coefficients=np.maximum(0.,ends-starts)/d
        # Sum only touching cells. Avoid calling the production sparse reducer.
        old=np.moveaxis(z,j,0)
        new=np.zeros((n,*old.shape[1:]),'d')
        for i,k in zip(*np.where(coefficients>0),strict=True):
            new[i]+=coefficients[i,k]*old[k]
        z=np.moveaxis(new,0,j)
    z[~mask]=0.
    np.abs(z,out=z)
    total=z.sum()
    result=[]
    for j in range(3):
        rest=tuple(k for k in range(3) if k!=j)
        mass=z.sum(rest)
        count=mask.sum(rest)
        check(not mass[count==0].any(),'Background response')
        result.append((count,mass/total if total>1.e-12 else np.zeros_like(mass)))
    return result
