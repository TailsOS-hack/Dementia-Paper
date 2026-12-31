"""Artificial headers and filenames only. No participant data or scans."""
from io import BytesIO
from unittest import TestCase
import gzip
import zipfile

import nibabel as nib
import numpy as np

from cortex.study import portable_release as rel, portable_audit as second


def fake(size=(64,64,64),spacing=(1.,1.,1.),xyz='mm',endian='<',q=True,s=True):
    h=nib.Nifti1Header(endianness=endian)
    h.set_data_shape(size)
    h.set_xyzt_units(xyz)
    h['vox_offset']=352
    h['magic']=b'n+1'
    a=np.diag([*spacing,1.])
    a[:3,3]=[3.,-10.,-1.]
    if q:
        h.set_qform(a,code=1)
    if s:
        h.set_sform(a,code=1)
    return h


def entry(name):
    item=zipfile.ZipInfo(rel.BASE+name)
    item.file_size=800
    return item


def listing():
    items=[]
    for i in range(86):
        subject=f'sub-{7000+i:04}'
        items.append(entry(f'64mT data/{subject}/ses-01/anat/{subject}_ses-01_run-1_T1w.nii.gz'))
        items.append(entry(f'64mT data/{subject}/ses-01/anat/{subject}_ses-01_run-1_T1w_acq-localizer.nii.gz'))
    for i in range(11):
        subject=f'sub-{9000+i:04}'
        for name in ('highres','lowres'):
            items.append(entry(f'3T data/{subject}/anat/{subject}_acq-{name}_T1w.nii.gz'))
    return items


class Geometry(TestCase):
    def test_sentinel_and_boundaries(self):
        for endian in ('<','>'):
            for shape,sp,expected in (
                    ((64,64,64),(1.,1.,2.),'reached'),
                    ((64,64,64),(.4,.5,1.),'reached'),
                    ((64,64,64),(.3999,.5,1.),'blocked'),
                    ((63,128,128),(1.,1.,1.),'blocked'),
                    ((102,128,128),(1.,1.,5.),'blocked'),
                    ((64,66,76),(2.0001,1.,1.),'blocked')):
                with self.subTest(endian=endian,shape=shape,sp=sp):
                    self.assertEqual(second.check(fake(shape,sp,endian=endian).binaryblock),expected)

    def test_missing_and_rotated(self):
        self.assertEqual(second.check(fake(q=False,s=False).binaryblock),'absent')
        for q,s in ((True,False),(True,True),(False,True)):
            for sign in (-1,1):
                # Oblique frames including negative handedness.
                a=np.asarray([[.8,.6,0,1],[-.6,.8,0,-2],[0,0,sign,5],[0,0,0,1]])
                h=fake(q=q,s=s)
                if q:h.set_qform(a,code=1)
                if s:h.set_sform(a,code=1)
                self.assertEqual(second.check(h.binaryblock),'reached')

    def test_extreme_corner_and_displaced_origin(self):
        h=fake()
        h['srow_z'][3]+=.03
        self.assertEqual(second.check(h.binaryblock),'ambiguous')
        h=fake()
        phi=.0004
        a=h.get_sform()
        a[:2,:2]=[[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]]
        h.set_sform(a,code=1)
        self.assertEqual(second.check(h.binaryblock),'ambiguous')
        h=fake()
        h['srow_z'][0]=.1
        self.assertEqual(second.check(h.binaryblock),'invalid')

    def test_invalid_headers(self):
        good=fake().binaryblock
        for f in (rel.parse,second.unpack):
            for d in (good[:-1], good[:344]+b'ni1\0', fake(xyz='meter').binaryblock,
                      fake(size=(12,15,17,2)).binaryblock):
                with self.assertRaises(ValueError): f(d)

    def test_select_protocol_from_name_and_reject_mistakes(self):
        entries=listing()
        selected,folders=rel.directory(entries)
        self.assertEqual(folders,86)
        self.assertEqual(len(selected),108)
        self.assertTrue(all('localizer' not in i.filename for _,i in selected))
        # Reuse the first synthetic low-field key in place of the last paired key.
        name=entries[0].filename.split('/anat/')[1].split('_')[0]
        other=entry(f'3T data/{name}/anat/{name}_acq-lowres_T1w.nii.gz')
        for changed in (entries[:-1],entries+[entries[0]],entries[:-1]+[other],
                        entries+[entry('other/unknown_T1w.nii.gz')]):
            with self.assertRaises(ValueError): rel.directory(changed)

    def test_read_only_header(self):
        h=fake().binaryblock
        content=BytesIO()
        with zipfile.ZipFile(content,'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('valid',gzip.compress(h+b'\0'*10_000))
            z.writestr('short',gzip.compress(h[:347]))
        with zipfile.ZipFile(content) as z:
            self.assertEqual(rel.header(z,z.getinfo('valid')),h)
            with self.assertRaises(ValueError):rel.header(z,z.getinfo('short'))
