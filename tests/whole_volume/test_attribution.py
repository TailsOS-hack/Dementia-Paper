"""Predefined stress, matching and permutation controls on synthetic anatomy."""
import unittest
import numpy as np
import torch
from types import SimpleNamespace
from cortex.study import attribution as xi
from cortex.study import stress
from cortex.study.shuffled import shuffle
from cortex.inference import Ensemble
from cortex.networks import make_model


def example():
    x=np.zeros((10,32,32,32),dtype='f')
    z,y,k=np.indices(x.shape[-3:])
    mask=(z-15)**2+(y-15)**2+(k-15)**2<=11**2
    x[1]=mask
    x[2]=mask&(k<=15)
    x[3]=mask&(k>15)
    x[0]=x[2]*.25+np.random.default_rng(5702).uniform(.01,.6,mask.shape)*mask
    return x


class AttributionTests(unittest.TestCase):
    def test_dice_and_rank(self):
        a=np.arange(100,dtype=float)
        m=np.ones(100,bool)
        self.assertAlmostEqual(xi.agreement(a,a*2,m)['rank'],1)
        self.assertEqual(xi.agreement(a,a*2,m)['dice'],1.)
        self.assertEqual(xi.agreement(a,99-a,m)['dice'],0.)
        self.assertIsNone(xi.agreement(a,np.zeros_like(a),m)['rank'])
        self.assertIsNone(xi.agreement(a,-a,m)['dice'])
        self.assertIsNone(xi.top(np.array([1]+[0]*10)))
        self.assertEqual(int(xi.top(a).sum()),10)

    def test_block_matching_and_substitution(self):
        x=example()
        obs=xi.Blocks(x,x[0])
        self.assertAlmostEqual(obs.total,x[1].sum())
        self.assertTrue(np.allclose(xi.block_sum(x).sum((1,2,3)),x.sum((1,2,3))))
        for f in (.05,.1,.2):
            tx=obs.highest(f)
            self.assertLess(abs(obs.fraction(tx)-f),.01)
            for low in (True,False):
                c,d=obs.control(tx,np.random.default_rng(1),low)
                self.assertFalse(set(tx)&set(c))
                self.assertEqual(len(tx),len(np.unique(c)))
                self.assertGreaterEqual(d['tissue_mismatch'],0.)
                self.assertLessEqual(d['occupancy_mismatch'],1.)
        mask=obs.mask(tx)
        self.assertEqual(int(mask.sum()),len(tx)*64)
        blur,other=xi.replacements(x)
        self.assertTrue(np.isfinite(other).all())
        y=stress.masked(x,blur,mask,True)
        self.assertTrue(np.array_equal(y[1:],x[1:]))
        self.assertTrue(np.array_equal(y[:,~mask],x[:,~mask]))
        self.assertTrue(np.array_equal(y[0,mask],blur[0,mask]))
        self.assertIsNone(xi.Blocks(x,np.zeros_like(x[0])).highest(.10))

    def test_stress_and_bounds(self):
        x=example()
        pert={k:(y,fn) for k,y,fn in xi.perturbations(x,8)}
        self.assertEqual(len(pert),11)
        for name,(changed,undo) in pert.items():
            self.assertEqual(changed.shape,x.shape)
            self.assertTrue(np.isfinite(changed).all())
            self.assertFalse(np.array_equal(x,changed))
            self.assertEqual(undo(changed[1]).shape,x.shape[1:])
            if name=='translation':
                self.assertTrue(np.array_equal(undo(changed[1]),x[1]))
        self.assertGreater(pert['dilation'][0][1].sum(),x[1].sum())
        self.assertLess(pert['erosion'][0][1].sum(),x[1].sum())
        self.assertTrue(list(xi.patches(x[1]>.1)))
        mass=xi.mass_profile(np.ones_like(x[1]),x[1]>.1)
        self.assertAlmostEqual(mass['outside'],(x[1]==0).mean())

    def test_control_weights(self):
        for arm in ['D','E']:
            net=Ensemble(arm,[make_model(arm) for _ in range(3)],dict(slope=1.,offset=0.,threshold=.5))
            partial=stress.randomized(net,False)
            total=stress.randomized(net,True)
            for a,b,c in zip(net.models,partial.models,total.models):
                self.assertFalse(torch.equal(a.fc.weight,b.fc.weight))
                self.assertTrue(torch.equal(b.fc.weight,c.fc.weight))
                self.assertTrue(torch.equal(next(a.encoder.parameters()),next(b.encoder.parameters())))
                self.assertFalse(torch.equal(next(a.encoder.parameters()),next(c.encoder.parameters())))
                if arm=='E':
                    self.assertGreater(float(b.regional.weight.detach().abs().sum()),0.)
                    self.assertTrue(torch.equal(b.regional.weight,c.regional.weight))

    def test_permutation(self):
        y=torch.tensor([0]*11+[1]*21)
        a=SimpleNamespace(y=y,folds=None)
        with self.assertRaises(ValueError):
            shuffle(a)
        a.folds=np.arange(32)%4
        order=shuffle(a)
        self.assertEqual(len(set(order.tolist())),32)
        self.assertTrue(torch.equal(a.y,y[order]))
        self.assertFalse(torch.equal(a.y,y))
        self.assertEqual(a.y.sum(),y.sum())

    def test_ci_people(self):
        s=xi.summary([None,1.,1.])
        self.assertEqual(s['ci'],[1.,1.])
        self.assertEqual(s['n'],2)
        self.assertIsNone(xi.summary([None])['mean'])
        self.assertIsNone(xi.summary([1.])['ci'])
        with self.assertRaises(ValueError):
            xi.summary([[1,2],[3,4]])


if __name__=='__main__':
    unittest.main()
