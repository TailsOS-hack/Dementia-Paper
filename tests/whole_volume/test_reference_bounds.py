"""Synthetic checks for direction reversal and population limits."""
import json
import math
import unittest
import numpy as np
import torch

from cortex import networks,inference
from cortex.study import reference_bounds as study


class ReferenceBounds(unittest.TestCase):
    def test_exhaustive_corners_and_interior(self):
        rng = np.random.default_rng(48)
        a = rng.normal(size=31)
        d = rng.normal(size=(8,31))
        lo,hi = study.bounds(a,d)
        cases = a+np.array([[math.fsum(v*w for v,w in zip(x,c,strict=True)) for c in d.T]
                            for x in study.VERTICES])
        np.testing.assert_allclose(lo,cases.min(0))
        np.testing.assert_allclose(hi,cases.max(0))
        v = a+np.einsum('ij,jk->ik',rng.random((400,8)),d)
        self.assertTrue(np.all((v>=lo)&(v<=hi)))
        self.assertFalse(np.any(np.isclose(cases,hi).all(1)))
        with self.assertRaises(ValueError):
            study.bounds(a,d[:7])
        with self.assertRaises(ValueError):
            study.bounds(a,np.full_like(d,np.nan))

    def test_strict_signs(self):
        lo = np.array([1.,-1.,-2.,0.,-1.,-1e-12])
        hi = np.array([2.,-.1,2.,1.,1e-12,1.])
        r = study.fractions(lo,hi)
        self.assertEqual((r['positive'],r['negative'],r['both'],r['boundary']),(1/6,1/6,1/6,.5))
        with self.assertRaises(ValueError):
            study.fractions(hi,lo)
        with self.assertRaises(ValueError):
            study.fractions(lo,hi,eps=-1.)

    def test_one_choice_is_not_each_person_minimum(self):
        pair = np.zeros((2,9))
        pair[0,1] = 1.
        pair[1,0:2] = [1.,-1.]
        r = study.shared(pair)
        self.assertEqual((r['minimum'],r['maximum']),(.5,.5))
        self.assertEqual(study.shared(pair[:1])['minimum'],0.)
        self.assertEqual(study.shared(pair[1:])['minimum'],0.)
        self.assertIsNone(study.shared(pair[1:])['maximum_interval'])
        with self.assertRaises(ValueError):
            study.shared(pair[:,:8])

    def test_one_average_per_person_and_ineligible_case(self):
        original = np.arange(1.,11.)
        ref = original.copy()
        d = np.zeros((8,10))
        d[1,-1] = -15.
        d[1,0] = 15.
        def record(i,raw,mat):
            v,c = study.assess(raw,ref,mat,.01)
            return dict(person=i,metrics=v,line=c,checks={'error':0.})
        cases = [record(1,original,d),record(1,original,d),record(2,original,0.*d),
                 record(3,0.*original,d),dict(person=4)]
        flow = study.summarize(cases)
        self.assertEqual((flow['eligible'],flow['eligible_people'],flow['usable_people']),(3,2,3))
        self.assertAlmostEqual(flow['estimates']['top_both']['mean'],.5)
        self.assertAlmostEqual(flow['estimates']['all_both']['mean'],1./15.)
        self.assertEqual(flow['estimates']['top_both']['missing'],2)
        self.assertEqual(flow['estimates']['all_positive']['missing'],1)
        self.assertLess(flow['shared']['minimum'],0.)
        json.dumps(flow,allow_nan=False)
        with self.assertRaises(ValueError):
            study.matched(flow,{**flow,'counts':{'original_predicted_eligible':4}})
        empty = study.summarize([dict(person=1)])
        self.assertEqual((empty['usable'],empty['eligible_people'],empty['shared']),(0,0,None))

    def test_real_network_interior_and_altered_endpoint(self):
        torch.manual_seed(748)
        data = torch.rand(10,16,16,16)
        data[2:] *= data[1]*.10
        data[6] = 0.
        models = [networks.make_model('E').eval() for _ in range(3)]
        with torch.no_grad():
            for i,model in enumerate(models):
                model.centre.copy_(torch.linspace(.025,.076,8)+.002*i)
                model.spread.fill_(.039+i*.001)
                model.regional.weight.copy_(torch.linspace(.9,-.2,8))
        net = inference.Ensemble('E',models,dict(slope=.82,offset=-.2,threshold=.52))
        x = data.numpy()
        orig = net.explain(x)
        modes,_,called = study.x4.calculate(x,net,orig.probability,orig.signed)
        terms,factor,errors = study.reconstruct(x,net,modes,called)
        self.assertGreater(factor,0)
        self.assertLess(max(errors.values()),1e-10)
        self.assertEqual(terms.shape,(8,16,16,16))
        self.assertGreater(np.abs(terms).max(),1e-5)
        self.assertLess(np.abs(terms[4]).max(),1e-14)
        # Independently construct each member's single-channel change.
        grid = torch.nn.functional.avg_pool3d(data[None,1:2].double(),4)[0,0]
        fore = grid/grid.mean()
        for j in range(8):
            if j==4:
                continue
            tissue = torch.nn.functional.avg_pool3d(data[None,j+2:j+3],4)[0,0].double()
            dx = fore-tissue/tissue.mean()
            beta = math.fsum(float(m.regional.weight[0,j].detach())*float(m.centre[j])/
                             float(m.spread[j]) for m in models)/3
            delta = torch.nn.functional.interpolate(dx[None,None],size=(16,16,16),
                        mode='trilinear',align_corners=False)[0,0].numpy()
            np.testing.assert_allclose(terms[j],delta*net.slope*factor*beta,atol=1e-8,rtol=1e-6)
        modes['tissue']['field'][0,0,0] += 1e-5
        with self.assertRaises(ValueError):
            study.reconstruct(x,net,modes,called)
