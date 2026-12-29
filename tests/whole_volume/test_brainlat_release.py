"""Synthetic intake, isolation, alignment and support tests. No remote access."""
import copy
import gzip
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import nibabel as nib
import numpy as np

from cortex import geometry
from cortex.study import brainlat_audit as audit, brainlat_prepare as setup, brainlat_release as src


def mock_table():
    people=[dict(participant_id='sub-1',session_id='ses-1',group='CN',age='60',sex='F')]
    mapping=[]
    headers=[]
    for i,tree in enumerate((src.UPDATED,'COB')):
        old='sub-COB4_T1w.nii.gz'
        name=f'image_{i}_T1w.nii.gz'
        path='sub-1/ses-1/anat/'+name
        base=dict(participant_id='sub-1',session_id='ses-1')
        mapping.append(dict(**base,modality='anat',old_path=tree+'/sub-COB4/anat/'+old,
                            old_filename=old,new_filename=name,new_path=path))
        headers.append(dict(**base,filename=path,Modality='MR',MagneticFieldStrength='',
                            Manufacturer='',MRAcquisitionType='3D',SliceThickness='1'))
    return people,headers,mapping


def encoded(name=b'text',voxel=2,order='<'):
    b=bytearray(368)
    struct.pack_into(order+'i',b,0,348)
    struct.pack_into(order+'f',b,108,368)
    b[4:4+len(name)]=name
    b[148:148+len(name)]=name
    b[328:328+len(name)]=name
    b[344:348]=b'n+1\0'
    b[348:352]=bytes([1,0,0,0])
    b[352:352+len(name)]=name
    b+=bytes([voxel])*16
    return gzip.compress(b,mtime=0)


def payload(a,b,extra=False):
    r=dict(src.link(*mock_table())[0][0],index=0)
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for n,p in zip(r['members'],[a,b],strict=True):
            z.writestr(n,p)
        if extra:
            z.writestr('../other','unexpected')
    data=stream.getvalue()
    r.update(size=len(data),archive=src.sha(data))
    return r,data


class ReleaseChecks(unittest.TestCase):
    def test_alias_order_and_missing_fields(self):
        people,h,m=mock_table()
        rows,n,q=src.link(people,h,m[::-1])
        self.assertEqual((len(rows),n,q),(1,1,2))
        self.assertEqual(rows[0]['paths'],[s['new_path'] for s in m])
        people[0]['age']=''
        self.assertIsNone(src.link(people,h,m)[0][0]['age'])
        people[0]['group']='MCI'
        self.assertFalse(src.link(people,h,m)[0])

    def test_break_links_on_either_side(self):
        for row,field,value in ((1,'participant_id','sub-2'),(1,'session_id','ses-2'),
                               (1,'MRAcquisitionType','2D'),(1,'SliceThickness','3'),
                               (2,'old_path','other/unknown/anat/a'),(2,'old_filename','other'),
                               (2,'modality','dwi'),(2,'new_filename','../fake')):
            table=mock_table()
            table[row][1][field]=value
            with self.assertRaises(ValueError):
                src.link(*table)

    def test_duplicate_rows(self):
        for i in range(3):
            tables=mock_table()
            tables[i].append(copy.deepcopy(tables[i][0]))
            with self.assertRaises(ValueError):
                src.link(*tables)

    def test_fixed_screen_requires_two_groups_per_center(self):
        values=[dict(center=c,y=y) for c in ('COB','PE') for y in (1,0) for _ in range(10)]
        self.assertEqual(src.group_filter(values[:-1]),['COB'])
        self.assertEqual(src.group_filter(values),['COB','PE'])

    def test_public_endpoints_and_pinned_listing(self):
        src.trusted(src.RAW)
        for url in ('http://huggingface.co','https://hf.co.invalid','https://@huggingface.co',
                    'https://huggingface.co:8443','file:///tmp/x'):
            with self.assertRaises(ValueError):
                src.trusted(url)
        with self.assertRaises(ValueError):
            src.filemap([])
        with self.assertRaises(ValueError):
            src.filemap([dict(type='file',path=src.PREFIX+'../file.zip')])

    def test_clean_leaves_only_voxels_and_required_header(self):
        for order in ('<','>'):
            blob=src.clean(encoded(order=order))
            self.assertEqual(len(blob),384)
            self.assertNotIn(b'text',blob)
            self.assertEqual(blob[348:368],bytes(20))
            self.assertEqual(blob[368:],bytes([2])*16)
            self.assertEqual(struct.unpack_from(order+'f',blob,108)[0],368)
        with self.assertRaises(ValueError):
            src.clean(gzip.compress(bytes(355)))

    def test_member_ambiguity_and_archive_changes(self):
        r,data=payload(encoded(),encoded(),True)
        with self.assertRaises(ValueError):
            src.extract(r,data)
        r,data=payload(encoded(),encoded())
        with self.assertRaises(ValueError):
            src.extract(r,data[:-1]+b'x')
        with self.assertRaises(ValueError):
            src.extract(dict(r,paths=r['paths'][:1]),data)

    def test_exact_alias_text_discrepancy_and_different_pixels(self):
        for other,identical,accepted in [(encoded(),True,True),(encoded(b'other'),False,True),
                                         (encoded(voxel=3),False,False)]:
            r,data=payload(encoded(),other)
            record,img=src.extract(r,data)
            self.assertEqual(record['equal'],identical)
            self.assertEqual(record['accepted'],accepted)
            self.assertEqual(img is not None,accepted)

    def test_offline_resume_checks_content_and_avoids_download(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(src,'download') as get:
            r,data=payload(encoded(),encoded())
            get.return_value=data,''
            folder=Path(tmp)
            receipt=src.verify(r,folder,True)
            self.assertEqual(receipt,src.verify(r,folder,False))
            self.assertEqual(receipt,src.verify(r,folder,True))
            self.assertEqual(get.call_count,1)
            with self.assertRaises(ValueError):
                src.verify(dict(r,archive='0'*64),folder,False)
            dest=folder/'0000.nii'
            with self.assertRaises(ValueError):
                src.store(dest,b'replacement')
            dest.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                src.verify(r,folder)

    def test_linked_destination_prohibited(self):
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'link'
            file.symlink_to(Path(tmp)/'new')
            with self.assertRaises(ValueError):
                src.store(file,b'test')
            self.assertFalse(file.exists())


class TechnicalChecks(unittest.TestCase):
    def test_duplicate_screen_is_symmetric(self):
        def item(file,pixel):
            return dict(files=[file,file],pixel=pixel,verified=True,real=False,
                        axes=True,spacing=True,mm=True)
        rows=[item('a','1'),item('b','1'),item('c','3'),item('d','4'),item('e','5')]
        prior=[('d','2'),('f','3')]
        self.assertEqual(audit.disposition(rows,prior),[['duplicate']]*4+[[]])
        rows[-1].update(real=True,axes=False)
        self.assertEqual(audit.disposition(rows,[])[-1],['component','axes'])
        self.assertEqual(audit.disposition([dict(files=['g','h'],verified=False,real=False)],[]),
                         [['copies']])

    def test_transform_policy_and_conflict(self):
        image=nib.Nifti1Image(np.zeros((65,65,65),np.int16),np.eye(4))
        image.header.set_xyzt_units('mm')
        image.set_qform(np.eye(4),code=0)
        image.set_sform(np.eye(4),code=2)
        self.assertTrue(audit.frame(image)['axes'])
        image.set_sform(np.eye(4),code=0)
        self.assertFalse(audit.frame(image)['axes'])
        bad=np.eye(4)
        bad[0,3]=.025
        image.set_sform(bad,code=2)
        self.assertFalse(audit.frame(image)['axes'])
        image.set_sform(np.diag([1,1,.3,1]),code=2)
        self.assertFalse(audit.frame(image)['spacing'])

    def test_never_load_unverified_or_component_image(self):
        with patch.object(audit,'verify_header',side_effect=AssertionError):
            x,out=setup.new(Path('.'),dict(issues=['component']))
            self.assertIsNone(x)
            self.assertFalse(out['accepted'])
            self.assertEqual(out['failure'],'component')

    def test_support_three_axes_flipped_and_oblique(self):
        mask=np.zeros((22,23,25),'u1')
        mask[2:12,1:22,3:18]=2
        mask[7,:,:]=0
        mask[9,22,21]=17
        for transform in (np.eye(4),np.eye(4)[[1,2,0,3]],
                          np.diag([-1.,1.,-1.,1]), np.array([
                        [.8,-.6,0,2],[.6,.8,0,0],[0,0,1,0],[0,0,0,1.]])):
            grid=geometry.make_grid(mask>0,transform)
            p=geometry.Projector(mask.shape,transform,grid)
            report,counts=setup.support(mask,p)
            self.assertEqual(counts,[9,22,16])
            self.assertEqual(report['covered'],9)
            shifted=grid.copy()
            shifted[0,3]+=400
            with self.assertRaises(ValueError):
                setup.support(mask,geometry.Projector(mask.shape,transform,shifted))

    def test_membership_and_rejection_cannot_change(self):
        entry={'center':'COB','issues':['duplicate']}
        row=dict(i=2,origin=entry,accepted=False,failure='duplicate',stage='intake')
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            setup.check(folder,2,entry,row)
            with self.assertRaises(ValueError):
                setup.check(folder,3,entry,row)
            with self.assertRaises(ValueError):
                setup.check(folder,2,dict(entry,center='Besga'),row)
            (folder/'002.npy').write_bytes(b'dummy')
            with self.assertRaises(ValueError):
                setup.check(folder,2,entry,row)
