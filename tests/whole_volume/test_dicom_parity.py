"""Synthetic scanner-geometry comparisons. No DICOM fixture downloads."""
import unittest
import nibabel as nib
import numpy as np
from cortex.study import dicom_parity as qa


class ReaderParity(unittest.TestCase):
    def setUp(self):
        self.raw = np.arange(12*18*15,dtype=np.float32).reshape(12,18,15)
        self.vol = self.raw.transpose(2,1,0)
        m = np.array([[0.,0.,1.2,0.],[-.8,0.,0.,0.],[0.,.9,0.,0.],[0.,0.,0.,1.]])
        self.ras = m
        self.sar = m[np.ix_([2,1,0,3],[2,1,0,3])]

    def ref(self,a=None,ras=None):
        m = nib.Nifti1Image(self.vol if a is None else a,self.ras if ras is None else ras)
        m.header.set_xyzt_units('mm')
        return m

    def test_permutation_and_flips_restore_exact_grid(self):
        ref = nib.as_closest_canonical(self.ref())
        r = qa.compare(self.raw,self.sar,ref)
        self.assertTrue(r['exact'] and r['passes'])
        self.assertEqual(r['voxels'],self.raw.size)
        self.assertLess(r['corner_error_mm'],.00001)
        m = self.ras.copy()
        m[:3,3] = [5,9,31]
        self.assertTrue(qa.compare(self.raw,self.sar,self.ref(ras=m))['passes'])

    def test_constant_linear_contrast_vs_wrong_order(self):
        x = qa.compare(self.raw,self.sar,self.ref(3.*self.vol+5))
        self.assertTrue(x['passes'])
        self.assertEqual(x['gain'],3.)
        self.assertEqual(x['offset'],5.)
        self.assertFalse(x['exact'])
        for alt in (-self.vol,self.vol[...,::-1]):
            self.assertFalse(qa.compare(self.raw,self.sar,self.ref(alt))['contrast_match'])

    def test_one_bad_voxel_and_scale_error(self):
        wrong = self.vol.copy()
        wrong[2,3,5] += 1
        r = qa.compare(self.raw,self.sar,self.ref(wrong))
        self.assertEqual(r['different'],1)
        self.assertFalse(r['passes'])
        m = self.ras.copy()
        m[0,2] *= 1.012
        r = qa.compare(self.raw,self.sar,self.ref(ras=m))
        self.assertTrue(r['exact'])
        self.assertFalse(r['direction_match'])
        self.assertFalse(r['passes'])

    def test_unresolved_units_or_coordinates(self):
        r = self.ref()
        r.header.set_xyzt_units('unknown')
        with self.assertRaises(ValueError):
            qa.compare(self.raw,self.sar,r)
        r = self.ref()
        r.set_qform(np.eye(4),code=1)
        with self.assertRaises(ValueError):
            qa.compare(self.raw,self.sar,r)
        with self.assertRaises(ValueError):
            qa.compare(self.raw,self.sar,self.ref(self.vol[:-1]))
        with self.assertRaises(ValueError):
            qa.compare(self.raw,self.sar,self.ref(self.vol*0))
