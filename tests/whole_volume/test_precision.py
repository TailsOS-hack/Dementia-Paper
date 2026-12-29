"""Reproduction boundaries for a score tied at the decision threshold."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.special import expit
import torch
from cortex import networks
from cortex.study import precision as px


class Precision(unittest.TestCase):
    def test_ties_follow_the_original_direction(self):
        t = .52
        below,above = np.nextafter(t,0.),np.nextafter(t,1.)
        r = px.decision_comparison([t,t,below,above],[below,above,t,t],t)
        self.assertEqual((r['n'],r['tied_reference']),(4,2))
        self.assertEqual((r['changed'],r['changed_ties'],r['changed_away_from_tie']),(2,1,1))
        self.assertEqual(r['maximum'],t-below)
        self.assertEqual(px.decision_comparison([t],[t],t)['changed'],0)

    def test_calibration_uses_the_two_actual_arithmetic_paths(self):
        v = np.random.default_rng(7713).normal(size=(33,3)).astype('f')
        a,b = .723456789,.5345678901
        r = px.formats(v,dict(slope=a,offset=b))
        self.assertTrue(np.array_equal(r['double'],expit(v.astype('d').mean(1)*a+b)))
        expected = [float(networks.score(list(torch.tensor(t).reshape(3,1)),a,b)[0]) for t in v]
        self.assertTrue(np.array_equal(r['single'],expected))
        self.assertTrue(np.any(r['double']!=r['single']))

    def test_any_disagreement_suppresses_all_estimates(self):
        good = px.decision_comparison([.6,.3],[.6,.3],.6)
        bad = px.decision_comparison([.6,.3],[.6-1e-9,.3],.6)
        tests = {k:good for k in ('original_single','numpy','numpy_vs_single')}
        self.assertTrue(px.eligible(px.audit.TOL,tests))
        for k in tests:
            self.assertFalse(px.eligible(px.audit.TOL,{**tests,k:bad}))
        moved = px.decision_comparison([.6,.3],[.61,.3],.6)
        self.assertFalse(px.eligible(px.audit.TOL,{**tests,'original_single':moved}))
        self.assertFalse(px.eligible({**px.audit.TOL,'map':1.1e-6},tests))
        with self.assertRaises(ValueError):
            px.eligible(px.audit.TOL,{'numpy':good})

    def test_full_summary_serializes_mixed_numpy_arithmetic_and_withholds_failures(self):
        a = np.zeros((10,4,4,4),dtype='f')
        a[1] = 1.
        net = SimpleNamespace(explain=lambda x:SimpleNamespace(
            raw=[0.,0.,0.],probability=.5,signed=np.zeros((4,4,4))))
        value = dict(logits=np.zeros(3),score=.5,identity=0.,
                     maps=dict(original=np.zeros((4,4,4))))
        cal = dict(slope=1.,offset=0.,threshold=.5)
        lock = dict(folds=[0],arms={'E':dict(calibration=cal,oof=[.5])})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'example.npz'
            np.savez(p,x=a)
            with (patch.object(px.fit,'manifest',return_value=[dict(split='train')]),
                  patch.object(px.fit,'load_array',side_effect=lambda *args:np.load(p,allow_pickle=False)),
                  patch.object(px,'original_batches',return_value=np.zeros((1,3))),
                  patch.object(px.audit,'replay',return_value=value),
                  patch.object(px.audit,'compare',return_value=dict(original_eligible=1))):
                for score in (.5,.49999999,.499998):
                    value['score'] = np.float64(score)
                    actual = px.analyze(Path(d),lock,{},[net],[None],'train')
                    s = json.loads(json.dumps(actual,allow_nan=False))
                    self.assertEqual(s['maximum_above_app_tolerance'],int(score<.499999))
                    self.assertEqual(s['permitted'],score==.5)
                    self.assertEqual('estimates' in s,score==.5)
                    self.assertEqual('counts' in s,score==.5)

    def test_invalid_values_stop_comparison(self):
        for v in ([],[1.01],[-.1],[np.nan],[np.inf],[.2,.2],[[.2]]):
            with self.assertRaises(ValueError):
                px.decision_comparison([.2],v,.2)
        for v in ([],[[1.,2.]],[[1.,np.inf,2.]],[[1.,-1.,np.nan]]):
            with self.assertRaises(ValueError):
                px.formats(v,dict(slope=1.,offset=0.))
        with self.assertRaises(ValueError):
            px.formats([[1.,2.,3.]],dict(slope=0.,offset=0.))
