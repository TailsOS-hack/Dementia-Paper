"""Calibration sensitivity must preserve folds, directions and paired denominators."""
import copy
import json
import math
import unittest
import numpy as np
from cortex.study import threshold_audit as audit


class ThresholdAudit(unittest.TestCase):
    def test_rank_including_ties_and_negative_classes(self):
        for n in (2,9,10,11,15,16,19,20,21,30,62):
            spec = audit.illustration(n)
            self.assertEqual(spec['rank'],n//10+1)
            self.assertAlmostEqual(spec['probability_at_least_target'],
                   sum(math.comb(n,j)*.1**j*.9**(n-j) for j in range(n//10+1,n+1)))
            y = np.r_[np.ones(n),np.zeros(7)]
            for vals in (np.linspace(0,2,n),np.arange(n)//3):
                v = np.r_[vals,np.linspace(-1,1,7)]
                p = 1/(1+np.exp(-v))
                cut = audit.seal.stats.operating_point(y,p)
                self.assertEqual(cut,p[spec['rank']-1])
        with self.assertRaises(ValueError):
            audit.illustration(0)

    def test_delete_records_changes_ranks_only_through_cases(self):
        y = np.array([1,1,1,1,0,0,0,0])
        z = np.array([0.,1.,2.,3.,-2.,-3.,.7,-.5])
        result = audit.delete(y,z,np.array([.1,.9,1.1]))
        self.assertEqual(audit.totals([result],1)['people_ever_changed'],2)
        self.assertEqual(audit.totals([result],1)['to_negative'],2)
        self.assertEqual(audit.totals([result],0)['changed'],0)
        self.assertEqual(audit.totals([result],None)['evaluations'],24)
        self.assertGreater(audit.totals([result],0)['largest_score_change'],0.)
        with self.assertRaises(ValueError):
            audit.delete(y,np.ones_like(z),np.array([.2]))

    def test_exact_fold_reconstruction_and_incomplete_pairs(self):
        rng = np.random.default_rng(1716)
        roles = np.repeat(np.arange(4),8)
        y = np.tile([0,1],16)
        outer = rng.normal(size=32)+y
        pairs = {pair:np.where(np.isin(roles,pair),rng.normal(size=32)+y,np.nan)
                 for pair in audit.base.PAIRS}
        truth = audit.seal.nested(y,roles,outer,pairs)
        result = audit.evaluate(y,roles,outer,pairs,truth)
        self.assertEqual(result['deletions']['all']['evaluations'],32*24)
        self.assertAlmostEqual(result['equal_class_brier'],result['brier'])
        self.assertEqual(result['deletions']['CN']['changed'],0)
        json.dumps(result,allow_nan=False)
        bad = copy.deepcopy(truth)
        bad['probability'][0] += 1e-12
        with self.assertRaises(ValueError):
            audit.evaluate(y,roles,outer,pairs,bad)
        pairs[(0,1)][-1] = 1.
        with self.assertRaises(ValueError):
            audit.evaluate(y,roles,outer,pairs,truth)
