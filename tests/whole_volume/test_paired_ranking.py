"""Synthetic tests for the matched pair experiment."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cortex.study import paired_ranking as p3


class TestPairedRanking(unittest.TestCase):
    y = np.r_[np.zeros(11,dtype=int),np.ones(21,dtype=int)]

    def test_all_ad_control_pairs_share_only_training_people(self):
        y = self.y
        pairs = p3.pairs(y)
        self.assertEqual(pairs,p3.pairs(y))
        self.assertEqual(set(pairs),{(a,b) for a in range(11,32) for b in range(11)})
        runs = set()
        for pair in pairs:
            roles,tag = p3.assign(y,pair)
            runs.add(tag)
            self.assertEqual(set(np.flatnonzero(roles==tag)),set(pair))
            np.testing.assert_array_equal(np.bincount(y[roles!=tag]),[10,20])
        self.assertEqual(len(runs),231)
        for bad in [(1,3),(11,12),(1,13),(13,-1),(32,0)]:
            with self.assertRaises(ValueError):
                p3.assign(y,bad)

    def test_sorted_predictions_and_invalid_training(self):
        pair = (28,7)
        roles,tag = p3.assign(self.y,pair)
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)/'weights'
            w.write_bytes(b'synthetic')
            row = dict(training_ids=np.flatnonzero(roles!=tag).tolist(),excluded_ids=[7,28],
                       train_logits=[0.]*30,excluded_logits=[-3.,.5],arm='B',seed=101,fold=tag,device='cpu',
                       model_hash=p3.digest(w),history=[dict(epoch=i+1,augmented_accuracy=0.,weighted_loss=1.)
                       for i in range(p3.networks.EPOCHS)])
            p3.validate(row,self.y,pair,'B',101,w,'cpu')
            self.assertEqual(p3.vote(p3.aligned(row,pair)),1.)
            self.assertEqual(p3.vote(p3.aligned(row,pair,[.7,.7])),.5)
            for change in (dict(training_ids=row['training_ids'][:-1]+[7]),dict(history=row['history'][1:]),
                           dict(excluded_logits=[1.,np.nan]),dict(model_hash='bad'),dict(arm='A')):
                with self.assertRaises(ValueError):
                    p3.validate({**row,**change},self.y,pair,'B',101,w,'cpu')

    def test_controls_fit_only_thirty(self):
        pair = (18,4)
        x = np.arange(32.)[:,None]
        x[list(pair)] = 500.
        def fake(z,y):
            self.assertEqual(z.shape,(30,1))
            self.assertEqual(y.sum(),20)
            self.assertFalse((z==500.).any())
            return dict(centre=[0.],scale=[1.],weights=[1.,0.])
        with patch.object(p3.freeze,'fit_control',side_effect=fake):
            np.testing.assert_equal(p3.controls(x,self.y,pair),[500.,500.])

    def test_crossed_sample_indices_and_jackknife(self):
        a = np.array([[1.,1.,1.],[0.,.5,.5]])
        ids = (np.array([[0,0],[1,1]]),np.array([[1,1,1],[0,0,0]]))
        z = p3.describe(a,ids)
        self.assertAlmostEqual(z['estimate'],4/6)
        np.testing.assert_allclose(z['interval'],[.025,.975])
        np.testing.assert_allclose(z['omitted_range'],[1/3,1])
        with self.assertRaises(ValueError):
            p3.describe(a,(ids[0],ids[1]+2))

    def test_logit_mean_precedes_voting(self):
        q = {k:np.zeros((2,3,2)) for k in p3.freeze.CONTROLS}
        q.update(A=np.zeros((2,3,3,2)),B=np.zeros((2,3,3,2)))
        q['B'][:,:,:,0] = [-1,-1,8]
        report = p3.summarize(q,draws=200)
        self.assertEqual(report['people'],5)
        self.assertEqual(report['pairs'],6)
        self.assertEqual(report['contrast']['B_better'],6)
        self.assertEqual(report['models']['A']['ties'],6)
        self.assertEqual(report['models']['B']['disagree'],6)
        self.assertEqual(report['contrast']['interval'],[.5,.5])
        np.testing.assert_equal(report['contrast']['per_seed'],[-.5,-.5,.5])
        q['A'][1,0,1,1] = np.nan
        with self.assertRaises(ValueError):
            p3.summarize(q,draws=20)
