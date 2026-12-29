"""Function-preserving transformations, valid comparisons and linked cases."""
import json
import unittest
import numpy as np
import torch
from cortex import networks,inference
from cortex.study import reference_fields as study


class ReferenceFields(unittest.TestCase):
    def example(self):
        torch.manual_seed(8294)
        x = torch.randn(10,16,16,16)
        x[1] = (x[1]>.2).float()
        x[2:] = .12*torch.rand_like(x[2:])*x[1:2]
        x[4] = 0.
        models = [networks.make_model('E').eval() for _ in range(3)]
        with torch.no_grad():
            for m in models:
                m.centre.copy_(torch.linspace(.045,.075,8))
                m.spread.copy_(torch.linspace(.035,.055,8))
                m.regional.weight.copy_(torch.linspace(-.4,.3,8))
        return x.numpy(),inference.Ensemble('E',models,dict(slope=.63,offset=.1,threshold=.47))

    def test_shifted_features_reproduce_readout_and_channel_terms(self):
        x,net = self.example()
        prior = net.explain(x)
        all_modes,checks,called = study.calculate(x,net,prior.probability,prior.signed)
        self.assertEqual(called,prior.called_ad)
        self.assertLess(checks['identity'],1e-12)
        self.assertLess(checks['projection'],1e-12)
        self.assertLess(checks['scale'],1e-12)
        self.assertEqual(all_modes['tissue']['missing'],1)
        for k in study.REFERENCE:
            np.testing.assert_allclose(all_modes[k]['original'],all_modes['original']['terms'],atol=1e-12)
        original = all_modes['original']['field']
        self.assertLess(np.ptp(all_modes['uniform']['field']-original),1e-12)
        self.assertGreater(np.ptp(all_modes['tissue']['field']-original),1e-8)
        metrics = study.compare(all_modes,x[1]>.1,called)
        self.assertAlmostEqual(metrics['uniform_rank'],1.)
        self.assertLess(metrics['foreground_rank'],1.)
        self.assertEqual(metrics['missing'],1)
        json.dumps(metrics,allow_nan=False)

    def test_tissue_sign_and_magnitude(self):
        a = torch.ones(1,28,3,3,3,dtype=torch.double)
        a[:,20:,1:] = 0.
        a[:,22] = 0.
        occ = torch.ones_like(a[:,:1])
        center = torch.linspace(.10,.50,8,dtype=torch.double)
        layer,scale,missing = study.transform(a,occ,center,'tissue')
        self.assertEqual(missing,1)
        torch.testing.assert_close(layer[:,20:].mean((2,3,4))[0],
                                   a[:,20:].mean((2,3,4))[0]-center)
        self.assertTrue(torch.all(layer[:,20,1:]==0.))
        self.assertTrue(torch.all(layer[:,27]<=0.))
        self.assertTrue(torch.all(layer[:,22]<0.))
        with self.assertRaises(ValueError):
            study.transform(a,occ*0.,center,'tissue')

    def test_fail_on_stale_probability_map_or_boundary(self):
        x,net = self.example()
        orig = net.explain(x)
        with self.assertRaises(ValueError):
            study.calculate(x,net,0.)
        with self.assertRaises(ValueError):
            study.calculate(x,net,orig.probability,orig.signed+.01)
        with self.assertRaises(ValueError):
            study.validate(study.LIMIT,False)
        with self.assertRaises(ValueError):
            study.validate({**study.LIMIT,'identity':1.1e-9},True)

    def test_balance_people_and_keep_undefined_outcomes(self):
        def item(person,kind,score):
            row = dict(person=person,condition=kind)
            if score is not None:
                row.update(metrics={'foreground_rank':score,'foreground_dice':None},
                           checks={k:0. for k in study.LIMIT})
            return row
        rows = [item(0,'standard',.9),item(0,'move',.5),item(1,'standard',.1),
                item(1,'move',None),item(2,'standard',None)]
        result = study.summarize(rows)
        self.assertEqual((result['people'],result['acquired'],result['usable_people']),(3,5,2))
        self.assertAlmostEqual(result['estimates']['foreground_rank']['mean'],.4)
        self.assertEqual(result['estimates']['foreground_rank']['missing'],1)
        self.assertIsNone(result['estimates']['foreground_dice']['mean'])
        pairs = study.paired(rows,'move')
        self.assertEqual(pairs['both'],1)
        self.assertAlmostEqual(pairs['foreground_rank']['mean'],-.4)
        self.assertIsNone(pairs['foreground_dice']['mean'])
        with self.assertRaises(ValueError):
            study.paired(rows+rows[:1],'move')
