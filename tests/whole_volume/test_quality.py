"""Synthetic Q1: split independence, direction, ties, unavailable measurements, transport."""
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import nibabel as nib
from scipy.stats import rankdata

from cortex import quality
from cortex.study import overlap, quality_fit as q, quality_metrics as m, quality_evaluate as v


class Warning(unittest.TestCase):
    def test_person_split_independent_of_acquisition_count_and_order(self):
        keys = [str(i) for i in range(148)]
        a = q.partition(keys*2+keys[8:])
        self.assertEqual(a,q.partition(keys[::-1]))
        self.assertEqual([list(a.values()).count(k) for k in range(-1,5)],[48]+[20]*5)
        with self.assertRaises(ValueError):
            q.partition(keys[:147])

    def test_invalid_pixels_or_sample_spacing(self):
        for n,spacing in [(64,1),(128,1),(128,.7),(128,1.3)]:
            with self.assertRaises(ValueError):
                quality.calculate(np.zeros((n,n,n),'f'),[spacing]*3)
        with self.assertRaises(ValueError):
            quality.score(np.ones(2),{} | {'columns':[0]})

    def test_canonical_overlap_and_intensity_affine_invariance(self):
        array = np.random.default_rng(15).random((129,130,128),dtype=np.float32)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.nii'
            affine = np.array([[0,-1,0,0],[0,0,1,0],[-1,0,0,0],[0,0,0,1.]])
            nib.save(nib.Nifti1Image(array,affine),path)
            data = q.measure(path)
            self.assertEqual(data['pixel'],overlap.pixel(path))
            self.assertIsNone(data['reason'])
            z = quality.calculate(array.T*4+8,[1,1,1])
            np.testing.assert_allclose(z,data['values'],atol=2e-6)

    def test_ridge_preserves_training_scale_and_excludes_test_images(self):
        rng = np.random.default_rng(180)
        rows = []
        for i,j in product(range(100),range(2)):
            x = rng.normal(size=len(quality.NAMES))
            x[quality.REFERENCE] += 3*j
            rows.append(dict(grade=1+j*2,participant=i,fold=i%5,values=x))
        model = q.fit(rows,[quality.REFERENCE])
        self.assertLess(model['grad_max'],.001)
        self.assertGreaterEqual(np.mean(np.array(model['oof'])[1::2]>=model['threshold']),.9)
        np.testing.assert_allclose(quality.score(np.full(len(x),1e4),model),
                                   quality.score(np.full(len(x),2e5),model))
        rows[0]['fold'] = -1
        with self.assertRaises(ValueError):
            q.fit(rows,[quality.REFERENCE])

    def test_auc_weights_match_explicit_resampling_with_ties(self):
        y,p = np.array([1,0,1,0,0,1]),np.array([.6,.3,.6,.6,.2,np.nan])
        w = np.array([[1,2,3,1,4,2],[1,1,1,1,1,1],[0,1,0,0,1,2]])
        pred = m.auc_weighted(y,p,w)
        self.assertTrue(np.isnan(pred[2]))
        for z,weight in zip(pred[:2],w[:2]):
            use = np.repeat(np.arange(len(p)),weight)
            use = use[np.isfinite(p[use])]
            n = y[use].sum()
            u = rankdata(p[use])[y[use]==1].sum()-n*(n+1)/2
            self.assertAlmostEqual(z,u/(n*(len(use)-n)))

    def test_failures_reduce_both_rates_and_entire_cluster_is_resampled(self):
        res = m.evaluate([0,0,1,1],[0,1,0,1],[np.nan,.9,.1,np.nan],.5,[1,0,1,0],200)
        self.assertEqual(res['measures']['coverage']['ci'],[.5,.5])
        self.assertEqual(res['measures']['balanced']['ci'],[.5,.5])
        self.assertEqual(res['measures']['auc']['estimate'],1.)
        self.assertLess(res['measures']['auc']['valid'],200)
        self.assertFalse(res['eligible'])

    def test_warning_gate_including_strict_lower_bound_and_no_best_grade(self):
        marks = [1,0]*6
        res = m.evaluate(np.repeat(range(6),2),marks,marks,.5,np.logical_not(marks),100)
        self.assertTrue(res['eligible'])
        res['measures']['balanced']['ci'][0] = .70
        self.assertFalse(m.eligible(res['measures']))
        res['measures']['balanced']['ci'][0] = .71
        res['measures']['best_false_alarm']['estimate'] = None
        self.assertFalse(m.eligible(res['measures']))

    def test_transport_scale_missing_and_duplicate_judgments(self):
        rows = [dict(participant='a',sequence=str(i)) for i in range(2)]
        ref = dict(participant_id='a',sequence='1',**dict(zip(v.RATERS,['1','4','n/a'])))
        self.assertEqual(v.judgments(rows,[ref]),[[None]*3,[1,4,None]])
        with self.assertRaises(ValueError):
            v.judgments(rows,[ref,ref])
        with self.assertRaises(ValueError):
            v.decode('0')
        records = []
        for j,g in enumerate([1,2,3,4,5]):
            records.append(dict(participant=str(j),condition='run',grade=g,median=g,observers=[g]*3,
                                values=[3-g-.5]*len(quality.NAMES)))
        model = dict(columns=[0],threshold=.5,center=[0],scale=[1],weights=[1,0])
        report,_ = v.analysis(records,model,True,reps=100)
        self.assertEqual(report['severe']['n'],2)
        self.assertEqual(report['measures']['auc']['estimate'],1)
        self.assertAlmostEqual(report['order']['rho'],-1)
