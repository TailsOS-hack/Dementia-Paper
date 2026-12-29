"""Tests use synthetic masks, invented scan pairs and untrained networks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cortex import inference,networks
from cortex.study import reference_retention as x6
from cortex.study.prepare import digest


def invariant(r):
    z = np.zeros((9,2))
    z[0] = r/2
    return z


def flow(people):
    return dict(people=people,eligible_people=people)


class Retention(unittest.TestCase):
    def test_repeats_are_not_independent_people(self):
        rows = [dict(person=0,z=invariant(1.)) for _ in range(10)]
        rows.extend([dict(person=1,z=invariant(3.)),dict(person=2),dict(person=3,z=None)])
        result = x6.estimate(rows,flow(2),np.zeros(8))
        self.assertEqual(result['fixed']['locked']['n'],2)
        self.assertEqual(result['fixed']['locked']['mean'],2.)
        self.assertEqual(result['fixed']['locked']['ci'],[1.,3.])
        self.assertAlmostEqual(result['optimum']['achieved'],2.)
        self.assertEqual(result['fixed']['locked_minus_tissue']['mean'],0.)
        self.assertEqual(result['positions'],22)
        self.assertEqual(result['excess'][0],0.)

    def test_transfer_does_not_adapt(self):
        # One case is minimized at u[0]=0, the rest at u[0]=1.
        first = invariant(0.)
        first[1] = .5
        other = invariant(1.)
        other[1] = -.5
        history = x6.estimate([dict(person=0,z=first)],flow(1))
        self.assertIsNone(history['fixed'])
        fixed = history['optimum']['choice']
        transfer = x6.estimate([dict(person=i,z=other) for i in range(4)],flow(4),fixed)
        self.assertEqual(fixed[0],0.)
        self.assertEqual(transfer['fixed']['locked']['mean'],1.)
        self.assertEqual(transfer['optimum']['achieved'],0.)
        self.assertGreater(transfer['excess'][0],.99999)
        self.assertEqual(transfer['fixed']['locked_minus_tissue']['mean'],1.)

    def test_averages_ratios_not_global_energy(self):
        a,b = invariant(0.),invariant(2.)
        b = np.repeat(b/100,100,axis=1)
        rows = [dict(person=0,z=a),dict(person=1,z=b)]
        result = x6.estimate(rows,flow(2),np.ones(8))
        self.assertAlmostEqual(result['fixed']['locked']['mean'],1.)
        self.assertEqual(result['positions'],202)

    def test_estimability_and_paired_interval(self):
        rows = [dict(person=0,z=None)]
        self.assertIsNone(x6.estimate(rows,flow(0),np.zeros(8))['optimum'])
        with self.assertRaises(ValueError):
            x6.estimate(rows,flow(0))
        rows = []
        for i in range(7):
            z = invariant(i)
            z[1] = .5
            rows.append(dict(person=i,z=z))
        result = x6.estimate(rows,flow(7),np.full(8,.25))
        self.assertEqual(result['fixed']['locked_minus_foreground']['ci'],[.25,.25])
        self.assertEqual(result['fixed']['locked_minus_tissue']['ci'],[-.75,-.75])
        with self.assertRaises(ValueError):
            x6.estimate(rows,flow(6),np.full(8,.25))

    def test_verify_parent(self):
        rows = [dict(person=0)]
        prior = x6.x5.summarize(rows)
        v = x6.verify(rows,prior)
        self.assertEqual(v['people'],1)
        self.assertEqual(v['eligible'],0)
        with self.assertRaises(ValueError):
            x6.verify(rows,dict(prior,eligible=1))

    def test_frozen_digest(self):
        with tempfile.TemporaryDirectory() as place:
            root = Path(place)
            folder = root/x6.ROOT
            folder.mkdir()
            sig = dict(item='sample')
            out = folder/'bridge.json'
            r = dict(signature=sig,summary=dict(eligible=11,optimum=dict(gap=1.e-9,choice=[.2]*8)))
            out.write_text(json.dumps(r))
            with patch.object(x6,'identity',return_value=sig):
                with self.assertRaisesRegex(ValueError,'frozen'):
                    x6.verified_choice(root)
                receipt = root/'retention-reference.sha256'
                receipt.write_text(digest(out)+'\n')
                np.testing.assert_equal(x6.verified_choice(root)[0],np.full(8,.2))
                r['summary']['optimum']['choice'][0] = 2.
                out.write_text(json.dumps(r))
                with self.assertRaisesRegex(ValueError,'frozen'):
                    x6.verified_choice(root)
                receipt.write_text(digest(out)+'\n')
                with self.assertRaisesRegex(ValueError,'feasible'):
                    x6.verified_choice(root)

    def test_original_positions_only(self):
        m = np.ones(21,dtype=bool)
        m[-1] = False
        field = np.zeros(21)
        field[[0,16,18,20]] = 9.,4.,4.,175.
        z = dict(original=dict(field=field),foreground=dict(field=field),
                 tissue=dict(field=field.copy()))
        d = np.zeros((8,21))
        d[0,:] = 100.
        d[0,[0,16]] = [-80.,1.]
        z['tissue']['field'] += d[0]
        tab,h,mass,err = x6.coefficients(z,m,True,d)
        self.assertLess(err,1.e-14)
        self.assertEqual(mass,13.)
        self.assertEqual(np.flatnonzero(h).tolist(),[0,16])
        # The negative term is clipped to zero, large changes outside H are ignored.
        self.assertAlmostEqual(x6.limits.retained(tab,np.ones(8)),5./13.)
        self.assertIsNone(x6.coefficients(z,m,False,d))
        z['tissue']['field'][16]+=1.
        with self.assertRaisesRegex(ValueError,'ratio'):
            x6.coefficients(z,m,True,d)

    def test_network_both_directions(self):
        torch.manual_seed(7490)
        data = torch.rand(10,16,16,16)
        data[2:] *= data[1]*.1
        data[6] = 0.
        x = data.numpy()
        models = [networks.make_model('E').eval() for _ in range(3)]
        for called in [True,False]:
            with torch.no_grad():
                for i,m in enumerate(models):
                    m.centre.copy_(torch.linspace(.025,.076,8)+.002*i)
                    m.spread.fill_(.039+i*.001)
                    m.fc.weight.zero_()
                    m.regional.weight.copy_(torch.linspace(.9,.2,8)*(1. if called else -1.))
            net = inference.Ensemble('E',models,dict(slope=.82,offset=-.2,threshold=.01 if called else .99))
            ref = net.explain(x)
            self.assertEqual(ref.called_ad,called)
            modes,_,_ = x6.x4.calculate(x,net,ref.probability,ref.signed)
            terms,_,_ = x6.x5.reconstruct(x,net,modes,called)
            selected = x6.coefficients(modes,x[1]>.1,called,terms)
            self.assertIsNotNone(selected)
            for u in (np.zeros(8),np.ones(8),np.linspace(.04,.97,8)):
                errors = x6.checked(x,net,modes,terms,called,u,selected)
                self.assertLess(max(errors.values()),1.e-10)
            altered = terms.copy()
            altered[1,0,0,0] += 1e-4
            with self.assertRaisesRegex(ValueError,'gradient check'):
                x6.checked(x,net,modes,altered,called,np.ones(8),selected)
            changed = copy.deepcopy(modes['original'])
            changed['logits'][0] += .0001
            with self.assertRaisesRegex(ValueError,'prediction'):
                x6.fixed_field(x,net,np.ones(8),called,changed)


if __name__=='__main__':
    unittest.main()
