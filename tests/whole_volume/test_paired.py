"""P2 augmentation, fold separation and optimization. All images are synthetic."""
from __future__ import annotations
import unittest

import numpy as np
import torch

from cortex.study import fit, paired_fit as p, paired_views as v
from cortex.study import paired_stats as m,paired_seal as s


class Views(unittest.TestCase):
    def test_shift_uses_only_covered_brain(self):
        mask = np.ones((18,32,28),dtype=bool)
        with self.assertRaisesRegex(ValueError,'crop tissue'):
            v.motion(mask.astype('f'),mask)

    def test_transforms_reproduce_with_distinct_signals_and_dimensions(self):
        sample = np.zeros((18,32,27),'f')
        sample[3:15,7:26,8:19] = np.arange(12)[:,None,None]+6
        results = []
        for kind in v.TRAIN+v.TEST:
            a = v.perturb(sample,sample>0,kind,4)
            self.assertEqual(a.shape,sample.shape)
            self.assertTrue(np.all(np.isfinite(a)))
            np.testing.assert_array_equal(a,v.perturb(sample,sample>0,kind,4))
            self.assertFalse(any(np.array_equal(a,z) for z in results))
            results.append(a)
        self.assertFalse(set(v.TRAIN)&set(v.TEST))

    def test_masking_both_omitted_roles_never_changes_outer_folds(self):
        original = np.tile(np.arange(4),8)
        ids = set()
        for pair in p.omissions('F'):
            roles,fold = p.split(original,pair)
            self.assertNotIn(fold,ids)
            ids.add(fold)
            self.assertEqual((roles==fold).sum(),8*len(pair))
            self.assertFalse(any(i in pair for i in original[roles!=fold]))
        self.assertEqual(len(p.omissions('E')),6)
        self.assertEqual(len(ids),11)
        np.testing.assert_array_equal(original,np.tile(np.arange(4),8))

    def test_same_logits_reduce_to_original_loss(self):
        a=torch.tensor([-3.,.2,.5,2.],requires_grad=True)
        y=torch.tensor([0.,0.,0.,1.])
        w=torch.tensor([.7,2.])
        loss=p.paired_loss(a,a,y,w)
        baseline=torch.nn.functional.binary_cross_entropy_with_logits(a,y,weight=w[y.long()])
        torch.testing.assert_close(loss,baseline)
        self.assertGreater(float(p.paired_loss(a,a+5,y,w).detach()),float(baseline.detach()))
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all())

    def test_one_epoch_roundtrip_has_no_omitted_influence(self):
        torch.manual_seed(51)
        torch.set_num_threads(2)
        x = torch.rand(16,10,16,16,16)
        d = fit.Partition.__new__(fit.Partition)
        d.arm,d.valid,d.x = 'E',None,x
        d.y = torch.tensor([0.,1.]*8)
        d.ratios = x[:,2:].mean((2,3,4))/x[:,1:2].mean((2,3,4))
        d.folds,k = p.split(np.repeat(range(4),4),(1,3))
        variants = [x*.95,x*.9]
        model,rec = p.run_paired(d,variants,101,k,'cpu',epochs=1)
        self.assertEqual(set(rec['training_ids']),{0,1,2,3,8,9,10,11})
        excluded = rec['excluded_ids']
        d.y[excluded] = 1-d.y[excluded]
        d.ratios[excluded] += 100
        d.x[excluded] *= 2
        for other in variants:
            other[excluded] *= 5
        twin,changed = p.run_paired(d,variants,101,k,'cpu',epochs=1)
        for key,value in model.state_dict().items():
            self.assertTrue(torch.equal(value,twin.state_dict()[key]))
        self.assertNotEqual(rec['excluded_logits'],changed['excluded_logits'])


class Nested(unittest.TestCase):
    def test_outer_labels_excluded_from_entire_calibration(self):
        y=np.tile([0,0,0,1,1,1,1,1],4)
        roles=np.repeat(np.arange(4),8)
        z=y*.5+np.sin(np.arange(len(y))*1.23)
        pairs={g:np.where(np.isin(roles,g),z+sum(g)*.02,np.nan) for g in p.PAIRS}
        first=s.nested(y,roles,z,pairs)
        y[roles==1]=1-y[roles==1]
        second=s.nested(y,roles,z,pairs)
        self.assertEqual(first['folds']['1'],second['folds']['1'])
        self.assertEqual(first['probability'][8:16],second['probability'][8:16])
        pairs[(1,2)][roles==3]=0
        with self.assertRaises(ValueError):
            s.nested(y,roles,z,pairs)

    def test_control_scaling_and_calibration_exclude_outer_values(self):
        y=np.tile([0,0,1,1],8)
        roles=np.repeat(np.arange(4),8)
        x=np.random.default_rng(72).normal(size=(32,2))
        before=s.nested_control(y,roles,x)
        x[roles==0] *= 900.
        after=s.nested_control(y,roles,x)
        self.assertEqual(before['folds']['0'],after['folds']['0'])

    def test_nested_selection_uses_each_inner_rule(self):
        models={k:dict(probability=[.2]*4,thresholds=[.1]*4,
                      folds={str(j):dict(balanced_accuracy=.6,brier=.3) for j in range(4)})
                for k in 'DE'}
        models['E']['folds']['2']['brier']=.29
        models['E']['folds']['3']['balanced_accuracy']=.7
        self.assertEqual(s.selection(models,np.arange(4))['chosen'],['D','D','E','E'])

    def test_fold_cutoffs_failures_and_denominators(self):
        y=[0,0,0,1,1,1]
        detail=m.details(y,[.51,.25,None,.51,.75,None],[.6,.5,.6,.5,.85,.6])
        self.assertEqual((detail['tp'],detail['tn'],detail['fp'],detail['fn']),(1,2,0,1))
        self.assertAlmostEqual(detail['balanced_accuracy'],.5)
        self.assertAlmostEqual(detail['accepted_balanced'],.75)
        self.assertAlmostEqual(detail['coverage'],4/6)
        self.assertAlmostEqual(detail['ppv'],1)
        self.assertAlmostEqual(detail['npv'],2/3)

    def test_stress_pairing_retains_failed_variants_and_limits_advance(self):
        y=np.repeat([0,1],6)
        x=np.repeat(np.where(y,.8,.2)[:,None],4,axis=1)
        z=x.copy()
        x[:,1:] += .1
        z[:,1:] += .02
        cuts={a:np.full(len(x),.5) for a in 'EF'}
        run=lambda:m.stressed(y,{'E':x,'F':z},cuts,['clean','noise','smooth','shift'],200)
        first=run()
        self.assertTrue(m.advance(first)['recommend_fresh_test'])
        self.assertAlmostEqual(first['difference']['absolute']['mean'],-.08)
        z[0,1]=np.nan
        second=run()
        self.assertFalse(m.advance(second)['recommend_fresh_test'])
        self.assertEqual(second['difference']['absolute']['n'],11)
        self.assertLess(second['difference']['stressed_balanced']['mean'],0.)
        z[:]=np.nan
        third=run()
        self.assertIsNone(third['difference']['absolute']['ci'])
        self.assertFalse(m.advance(third)['recommend_fresh_test'])

    def test_one_cutoff_matches_original_metrics(self):
        y=np.array([0,1]*8)
        raw=np.random.default_rng(5).random(len(y))
        raw[5]=np.nan
        before=m.stats.evaluate(y,raw,.47)
        after=m.details(y,raw,.47)
        for k in ['balanced_accuracy','sensitivity','accuracy','tp','tn','fp','fn','brier','auroc']:
            self.assertEqual(before[k],after[k])
