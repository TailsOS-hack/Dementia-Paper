"""One structural record per eligible adult, no clinical information."""
from pathlib import Path
import hashlib
from tempfile import TemporaryDirectory
import unittest

from cortex.study.norm_fetch import parse_pointer, select, verify


def path(tag,run=''):
    return f'{tag}/anat/{tag}{run}_T1w.nii.gz'


class ReferenceFetch(unittest.TestCase):
    def test_single_run_and_age(self):
        people=[dict(participant_id='sub-'+k,age=v,gender='female')
                for k,v in zip('abcde',('39.9','40','56','78','16'))]
        files=[path('sub-'+k) for k in 'abde']
        files.extend([path('sub-c','_run-01'),path('sub-c','_run-02'),
                      'derivatives/'+path('sub-e'),'sub-d/anat/sub-d_FLAIR.nii.gz'])
        self.assertEqual([r['age'] for p,r in select('basel',people,files)],[40.,78.])
        for rows,parts in ((people+people[:1],files),(people,files+files[:1]),
                           (people,files+[path('sub-absent')])):
            with self.assertRaises(ValueError):
                select('basel',rows,parts)

    def test_exact_demographics_and_no_unrelated_fields(self):
        row=dict(participant_id='sub-test',sex='O',race='Prefer not to respond',
                 ethnicity='Other',age='63',extra='discard')
        rec=select('temple',[row],[path('sub-test')])[0][1]
        self.assertEqual(rec['sex'],'O')
        self.assertEqual(rec['race'],row['race'])
        self.assertNotIn('extra',rec)
        for age in ('17','nan','inf','n/a'):
            with self.assertRaises(ValueError):
                select('temple',[dict(row,age=age)],[path('sub-test')])

    def test_matched_reference(self):
        b=b'a'*400001
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'image.nii.gz'
            for kind,label in (('SHA256E','sha256'),('MD5E','md5')):
                sha=hashlib.new(label,b).hexdigest()
                ref=f'{kind}-s{len(b)}--{sha}.nii.gz'.encode()
                self.assertEqual(parse_pointer(ref),(len(b),label,sha))
                f.write_bytes(b)
                self.assertEqual(verify(f,ref)['digest'],hashlib.sha256(b).hexdigest())
                f.write_bytes(b'x'+b[1:])
                with self.assertRaises(ValueError):
                    verify(f,ref)
                with self.assertRaises(ValueError):
                    parse_pointer(ref.replace(b'400001',b'0'))
                with self.assertRaises(ValueError):
                    parse_pointer(ref.replace(kind.encode(),b'UNKNOWN'))

    def test_prior_and_acquisition_check(self):
        import nibabel as nib
        import numpy as np
        from cortex.study.norm_audit import pull
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'images').mkdir()
            (d/'pointers').mkdir()
            f=d/'images/t1.nii.gz'
            rng=np.random.default_rng(12)
            array=rng.integers(0,8000,(100,100,92),dtype='i2')
            patient=dict(participant='sub-example',age=48.)
            for mismatch in (False,True):
                im=nib.Nifti1Image(array,np.eye(4))
                im.header.set_xyzt_units('mm')
                moved=np.eye(4)
                moved[1,3]=float(mismatch)
                im.set_qform(moved,code=1)
                im.set_sform(np.eye(4),code=1)
                nib.save(im,f)
                h=hashlib.sha256(f.read_bytes()).hexdigest()
                data=f'SHA256E-s{f.stat().st_size}--{h}.nii.gz'.encode()
                sha=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
                key=dict(sha=sha,size=len(data))
                (d/'pointers/t1.nii.gz.txt').write_bytes(data)
                row=dict(**verify(f,data),**patient)
                scan=pull(d,row,patient,path('sub-example'),key)
                self.assertEqual(scan['planes'],92)
                self.assertEqual(scan['axes'],not mismatch)
                with self.assertRaises(ValueError):
                    pull(d,row,patient,path('sub-other'),key)
