"""Local T1 reader parity against an independently supplied NIfTI conversion.

No model, visualization, registration, resampling, or explicit participant information.
Input pairs must be authorized, de-identified representations of the same acquisition.
"""
from __future__ import annotations
from pathlib import Path
import argparse
from itertools import product
import json
import nibabel as nib
import numpy as np
from cortex.dicom_io import read_scan

MAX_ERROR_MM = .1
MAX_NORMALIZED_ERROR = 1e-5


def verify(ok):
    if not ok:
        raise ValueError('Invalid image or inconsistent spatial reference.')


def canonical(image):
    verify(len(image.shape)==3 and min(image.shape)>1 and
           np.isfinite(image.affine).all() and np.linalg.matrix_rank(image.affine)==4)
    c = nib.as_closest_canonical(image)
    verify(nib.aff2axcodes(c.affine)==('R','A','S'))
    return c.get_fdata(dtype=np.float32,caching='unchanged'),c.affine[:3,:3]


def corner_error(shape,a,b):
    corners = np.asarray(list(product(*[(0,d-1) for d in shape])))
    diff = np.einsum('ij,nj->ni',a-b,corners)
    return float(np.linalg.norm(diff,axis=1).max())


def compare(raw,sar,reference):
    """Compare relative physical coordinates. Cortex intentionally discards scanner origins."""
    verify(raw.ndim==3 and np.isfinite(raw).all() and sar.shape==(4,4))
    verify(reference.header.get_xyzt_units()[0]=='mm')
    sform,s = reference.get_sform(coded=True)
    qform,q = reference.get_qform(coded=True)
    verify(bool(s or q))
    if s and q:
        verify(corner_error(reference.shape,sform[:3,:3],qform[:3,:3])<=MAX_ERROR_MM)
    ras = sar[np.ix_([2,1,0,3],[2,1,0,3])]
    own = nib.Nifti1Image(raw.transpose(2,1,0),ras)
    x,a = canonical(own)
    y,b = canonical(reference)
    verify(x.shape==y.shape and np.isfinite(y).all())
    error = corner_error(x.shape,a,b)
    # Positive affine intensity transforms preserve contrast ordering. Estimate
    # only from extrema, then check the residual on every voxel independently.
    lo,hi = float(x.min()),float(x.max())
    minimum,maximum = float(y.min()),float(y.max())
    verify(hi>lo and maximum>minimum)
    gain = (maximum-minimum)/(hi-lo)
    offset = minimum-gain*lo
    direct,scaled = 0.,0.
    different = 0
    for m,n in zip(x,y):
        different += int((m!=n).sum())
        v = m.astype('d')
        direct = max(direct,float(np.abs(v-n).max()))
        scaled = max(scaled,float(np.abs(v*gain+offset-n).max()))
    residual = scaled/(maximum-minimum)
    return dict(frames=len(raw),voxels=int(raw.size),different=different,
                direction_match=bool(error<=MAX_ERROR_MM),corner_error_mm=error,
                exact=different==0,max_absolute=direct,gain=gain,offset=offset,
                max_scaled_relative=residual,contrast_match=bool(residual<=MAX_NORMALIZED_ERROR),
                passes=bool(error<=MAX_ERROR_MM and residual<=MAX_NORMALIZED_ERROR))


def parity(path,reference):
    raw,matrix,meta = read_scan(path)
    verify(not meta['flat'] and len(raw)==meta['slices'])
    return compare(raw,matrix,nib.load(reference))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dicom',type=Path)
    cli.add_argument('nifti',type=Path)
    args = cli.parse_args()
    try:
        result = parity(args.dicom,args.nifti)
    except Exception:
        raise SystemExit('Could not establish DICOM and NIfTI parity. Check this pair privately.') from None
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    raise SystemExit(0 if result['passes'] else 1)
