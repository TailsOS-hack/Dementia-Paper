"""WHV-V5 additional verification. Whole-stack GDCM read and privacy refusals."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings
import zipfile

import numpy as np
import pydicom
import SimpleITK as sitk

from cortex import dicom_io
from cortex.study import phantom_source as src,phantom_reader as primary
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


def collect(z,items,k):
    """Repeat partitioning without using the first reader's groups."""
    grouped=defaultdict(list)
    tags=['StudyInstanceUID','SeriesInstanceUID','PatientIdentityRemoved','ImagePositionPatient',
          'ImageOrientationPatient','PixelPaddingValue']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        for name in sorted(items,reverse=True):
            if name.split('/')[2]!='mrbias_testset_'+k:
                continue
            ds=pydicom.dcmread(BytesIO(z.read(name)),stop_before_pixels=True,specific_tags=tags)
            require('PixelPaddingValue' not in ds,'Review the padding convention before comparison')
            blocked=str(ds.get('PatientIdentityRemoved','')).strip().casefold()=='no'
            grouped[str(ds.StudyInstanceUID),str(ds.SeriesInstanceUID)].append(
                (name,blocked,ds.get('ImagePositionPatient'),ds.get('ImageOrientationPatient')))
    return list(grouped.values())


def archive(z,names):
    b=BytesIO()
    with zipfile.ZipFile(b,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as f:
        for index,name in enumerate(names):
            f.writestr(f'part-{index+1}',z.read(name))
    return b.getvalue()


def geometry(z,entries,folder,raw,sar):
    """GDCM volume mode, ordered by the physical normal. All planes get four checks."""
    d=np.reshape(np.asarray(entries[0][3],float),(2,3))
    n=np.cross(*d)
    ordered=sorted(entries,key=lambda v:sum(float(x)*y for x,y in zip(v[2],n,strict=True)))
    require(not any(e[1] for e in ordered),'A restricted object was decoded')
    with TemporaryDirectory(dir=folder,prefix='gdcm-') as t:
        names=[]
        for j,(name,*_) in enumerate(ordered):
            p=Path(t)/f'{j:06}.dcm'
            p.write_bytes(z.read(name))
            names.append(str(p))
        reader=sitk.ImageSeriesReader()
        reader.SetImageIO('GDCMImageIO')
        reader.SetFileNames(names)
        reader.SetOutputPixelType(sitk.sitkFloat64)
        vol=reader.Execute()
        a=sitk.GetArrayViewFromImage(vol)
        require(a.shape==raw.shape and np.array_equal(a,raw),'GDCM stack differs')
        origin=np.array(vol.GetOrigin())
        max_mm=0.
        for k in range(len(ordered)):
            for i in (0,raw.shape[2]-1):
                for j in (0,raw.shape[1]-1):
                    x,y,h=vol.TransformIndexToPhysicalPoint((i,j,k))-origin
                    local=(sar @ np.array([k,j,i,1.]))[:3]
                    max_mm=max(max_mm,float(np.linalg.norm(local-[h,-y,-x])))
        require(max_mm<=.1,'Whole-stack coordinates differ')
        return raw.size,max_mm


def repeat(z,items,key,stats,folder):
    by_status=Counter()
    blocked=planes=voxels=0
    maximum=0.
    batches=collect(z,items,key)
    require(len(batches)==stats['series'] and
            sum(len(g) for g in batches)==src.N[key]==stats['images'],'Incorrect series count')
    for group in batches:
        names=[e[0] for e in group]
        marked=any(e[1] for e in group)
        try:
            raw,sar,meta=dicom_io.read_scan(archive(z,names[1::2]+names[::2]))
        except dicom_io.DicomError as e:
            require(not isinstance(e,dicom_io.SeriesSelectionRequired),'Unexpected series split')
            require(marked==('marked as identifiable' in str(e)), 'Privacy refusal differs')
            blocked+=int(marked)
            by_status['rejected']+=1
            continue
        require(not marked and len(raw)==len(group)==meta['slices'],'Unverified native series')
        if len(raw)==1:
            require(sar is None and meta['flat'],'Expected single-frame preview')
            by_status['single']+=1
        else:
            require(sar is not None,'Lost spatial transform')
            by_status['restricted' if meta['inspection'] else 'volume']+=1
            size,mm=geometry(z,group,folder,raw,sar)
            voxels+=size
            maximum=max(maximum,mm)
            planes+=len(raw)
    require(by_status==stats['outputs'] and planes==stats['planes_checked'] and
            voxels==stats['voxels'] and not stats['changed_message'],'Different scanner counts')
    return dict(privacy=blocked,voxels=voxels,planes=planes,
                max_stack_error_mm=maximum if voxels else None,series=len(batches))


def audit(root):
    d=src.folder(root)
    private(d)
    first=d/'summary.json'
    doc=read(first)
    require(doc['method']==src.method() and doc['reader_program']==digest(Path(primary.__file__)) and
            doc['geometry_program']==digest(Path(primary.ref.__file__)) and
            set(doc['results'])==set(src.N),'Different original procedure')
    primary.postcheck(doc['results'])
    with zipfile.ZipFile(d/'upstream.zip') as z:
        items=src.inventory(z)
        src.verify(z,items)
        audit={}
        for k in src.N:
            audit[k]=repeat(z,items,k,doc['results'][k],d)
            print('V5 · verified whole series in set',k,flush=True)
    result=dict(source=digest(first),review=digest(Path(__file__)),sets=audit)
    p=d/'recheck.json'
    require(not p.is_symlink() and (not p.exists() or read(p)==result),'New audit or changed result')
    if not p.exists():
        write_json(p,result)
    require(read(p)==result,'Receipt differs')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    audit(cli.parse_args().root)
