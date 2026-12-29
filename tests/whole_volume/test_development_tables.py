"""Independent metric checks and suppression logic use synthetic records."""
import unittest

import numpy as np

from cortex.study import development_tables as tables,paired_stats


class TestReporting(unittest.TestCase):
    def test_shared_model_comparisons(self):
        v = tables.rank_pairs([1,0,1,0],[.8,.7,.2,.1],[0,0,1,1])
        self.assertEqual(v['shared'],1.)
        self.assertEqual(v['different'],.5)
        self.assertEqual(v['all'],.75)
        self.assertEqual(v['within'],2)
        with self.assertRaises(ValueError):
            tables.rank_pairs([1,0,1,0],[.8,.7,.2,.1],[0,1,0,1])

    def test_ties_calibration_bins_and_checks(self):
        y = np.tile([1,0],4)
        p = np.array([1.,.9,.4,.4,.2,.5,0.,0.])
        g = np.repeat(np.arange(4),2)
        t = np.repeat([.5,.6,.6,.02],2)
        expected = paired_stats.details(y,p,t)
        out = tables.summarize(y,p,t,g,expected)
        self.assertEqual(out['rank']['ties'],2)
        self.assertEqual(out['bins'][-1]['bin'],4)
        self.assertEqual(out['bins'][-1]['n'],2)
        self.assertIsNone(out['calibration_fit'])
        with self.assertRaises(ValueError):
            tables.summarize(y,p,t,g,{**expected,'correct':0})
        with self.assertRaises(ValueError):
            tables.summarize(y,p,t+np.arange(len(t))*.01,g,expected)

    def test_demographic_suppression(self):
        y = np.repeat([1,0],10)
        p = y*.7+.1
        t = np.ones(20)*.5
        rows = [dict(code='2' if i%2 else '1',age=75 if i%2 else 66,split='train') for i in range(20)]
        data = tables.strata(y,p,t,rows)
        self.assertEqual(data['age']['at_least_75']['specificity']['n'],5)
        self.assertLess(data['age']['at_least_75']['specificity']['ci'][0],.5)
        rows[1]['code'] = '1'
        self.assertEqual(tables.strata(y,p,t,rows)['code'],dict(suppressed=True))
        rows[0]['split'] = 'val'
        with self.assertRaises(ValueError):
            tables.strata(y,p,t,rows)
