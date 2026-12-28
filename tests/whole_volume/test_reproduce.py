import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cortex.study.reproduce import call_differences, map_differences, max_error


class ReproductionTests(unittest.TestCase):
    def test_calls_use_separate_cutoffs(self):
        def m(cut):
            return dict(probabilities=[.5,.6,.7],results={'threshold':cut})
        result = call_differences(m(.5),m(.6))
        self.assertEqual(result['changed_calls'],1)
        self.assertEqual(result['score_max_difference'],0)
        self.assertAlmostEqual(result['threshold_difference'],.1)

    def test_incomparable(self):
        for a,b in [([1],[1,2]),([0],[np.nan]),([],[]),([[1]],[1])]:
            with self.assertRaises(ValueError):
                max_error(a,b)

    def test_map_content_and_missingness(self):
        with TemporaryDirectory() as t:
            a, b = [Path(t)/folder for folder in ('a','b')]
            for root in (a,b):
                root.mkdir()
                np.savez_compressed(root/'array.npz',signed=[-1.,1.],components=[2.,1.])
            keys={'array.npz'}
            self.assertEqual(map_differences(a,b,keys),
                             dict(count=1,identical_files=1,max_difference=0.))
            np.savez_compressed(b/'array.npz',signed=[-1.,1.],components=[2.,2.])
            self.assertEqual(map_differences(a,b,keys),
                             dict(count=1,identical_files=0,max_difference=1.))
            with self.assertRaises(ValueError):
                map_differences(a,b,{'other.npz'})
            np.savez_compressed(b/'array.npz',signed=[-1.,1.])
            with self.assertRaises(ValueError):
                map_differences(a,b,keys)


if __name__ == '__main__':
    unittest.main()
