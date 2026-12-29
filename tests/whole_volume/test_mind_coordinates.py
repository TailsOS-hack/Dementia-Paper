"""Synthetic scanner-space and aligned-space checks."""
import unittest
import numpy as np
import nibabel as nib
from cortex.study.mind_coordinates import transforms,compare


def example(second,code=2):
    image = nib.Nifti1Image(np.zeros((24,27,32),'f'),np.eye(4))
    image.set_qform(np.eye(4),code=1)
    image.set_sform(second,code=code)
    return image


class Coordinates(unittest.TestCase):
    def test_translation_is_put_in_array_order(self):
        second = np.eye(4)
        second[:3,3] = [3,-4,0]
        maps,distance = transforms(example(second))
        np.testing.assert_allclose(maps['scanner'],np.eye(4))
        np.testing.assert_allclose(maps['aligned'][:3,3],[0,-4,3])
        self.assertEqual(distance,5.)

    def test_reject_folds_even_with_matching_handedness(self):
        with self.assertRaisesRegex(ValueError,'axis directions'):
            transforms(example(np.diag([-1,-1,1,1])))

    def test_require_codes_same_zooms_and_bounded_motion(self):
        shift = np.eye(4)
        shift[0,3] = 20
        self.assertEqual(transforms(example(shift))[1],20)
        shift[0,3] = 20.1
        for im in [example(shift),example(np.diag([1.01,1,1,1])),example(np.eye(4),1)]:
            with self.assertRaises(ValueError):
                transforms(im)

    def test_retain_paired_threshold_crossings(self):
        rec = compare([(.4,.5),(.7,.65)],.5)
        self.assertEqual(rec['changed'],1)
        self.assertAlmostEqual(rec['absolute']['mean'],.075)
        self.assertEqual(rec['frequency']['mean'],.5)
