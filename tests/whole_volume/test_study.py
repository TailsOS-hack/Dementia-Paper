import unittest
from types import SimpleNamespace
import numpy as np
import torch
from scipy.special import expit
from cortex.networks import make_model, SEEDS, ARMS, SPARSE
from cortex.study.fit import split_folds, run_fit, Partition, augment
from cortex.study.statistics import (exact, calibrate, operating_point, evaluate, paired,
                                     mci_summary, average_precision, auc)


def fixture(arm):
    obj = object.__new__(Partition)
    obj.arm = arm
    obj.y = torch.tensor([0.,1.,0.,1.,1.,0.,1.,0.])
    obj.folds = split_folds(obj.y.numpy())
    obj.ratios = torch.rand(8,8)
    obj.x = torch.rand(8,10 if arm=='E' else 1,64,16,16)
    if arm=='C':
        obj.x = torch.rand(8,1,16,16,16)
    obj.valid = torch.ones(8,64) if arm=='N' else None
    return obj


class Statistics(unittest.TestCase):
    def test_real_counts(self):
        y = [1]*9+[0]*10
        m = evaluate(y,np.ones(19),.5)
        self.assertEqual([m['specificity'],m['sensitivity'],m['balanced_accuracy']], [0,1,.5])
        self.assertAlmostEqual(exact(0,10)[1],.3084971078)
        self.assertAlmostEqual(m['auroc'],.5)
        self.assertAlmostEqual(m['average_precision'],9/19)

    def test_threshold_and_failures(self):
        self.assertEqual(operating_point([1,1,0,0],[.4,.8,.2,.3]),.4)
        with self.assertRaises(ValueError):
            operating_point([1,1,0,0],[np.nan,.8,.2,.3])
        out = evaluate([1,1,0,0],[np.nan,.8,.2,np.nan],.5)
        self.assertEqual((out['balanced_accuracy'],out['coverage'],out['accepted_accuracy']),(.5,.5,1))
        self.assertEqual([out['tp'],out['tn'],out['fn'],out['fp']],[1,1,0,0])
        with self.assertRaises(ValueError):
            evaluate([1,2],[.9,.4],.7)
        with self.assertRaises(ValueError):
            calibrate([1,0],[5,5])
        c,p=calibrate([1,0,1,0],[1.,-1.,2.,-2.])
        self.assertTrue(np.allclose(p,expit(np.array([1.,-1.,2.,-2.])*c['slope']+c['offset'])))
        self.assertGreater(c['slope'],0)

    def test_site_weighting_and_mci(self):
        y=[0,1,0,1,0,1,0,1]
        b=np.array(y,float)
        a=b.copy()
        a[:2]=1-a[:2]
        out=paired(y,['x']*2+['y']*6,np.arange(8),b,.5,a,.5)
        self.assertAlmostEqual(out['delta'],.5)
        self.assertTrue(out['degenerate'])
        self.assertEqual(out['minimum_cell'],1)
        with self.assertRaises(ValueError):
            paired(y,['x']*8,[0]*8,b,.5,a,.5)
        desc=mci_summary([.8,.7,.1,.4,np.nan],.5)
        self.assertEqual((desc['eligible'],desc['scored'],desc['fraction']),(5,4,.5))
        self.assertNotIn('accuracy',desc)

    def test_folds(self):
        y=np.array([0]*11+[1]*21)
        f=split_folds(y)
        self.assertTrue(np.array_equal(np.bincount(f),[8,8,8,8]))
        for k in range(4):
            self.assertEqual(set(y[f==k]),{0,1})
        self.assertTrue(np.array_equal(f,split_folds(y)))


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_same_ab_parameters(self):
        torch.manual_seed(101)
        a=make_model('A')
        torch.manual_seed(101)
        b=make_model('B')
        for i,j in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(i,j)
        x=torch.randn(2,1,64,16,16)
        torch.testing.assert_close(a(x),b(x[:,:,SPARSE]))

    def test_padding_and_chunk_parity(self):
        net=make_model('N').eval()
        x=torch.rand(2,1,13,24,24,requires_grad=True)
        a=net(x)
        da=torch.autograd.grad(a.sum(),x)[0]
        b=net(x,chunk=5)
        db=torch.autograd.grad(b.sum(),x)[0]
        torch.testing.assert_close(a,b,atol=1e-6,rtol=0)
        torch.testing.assert_close(da,db,atol=1e-6,rtol=0)
        padded=torch.cat((x,torch.rand(2,1,7,24,24)),2)
        valid=torch.cat((torch.ones(2,13),torch.zeros(2,7)),1)
        torch.testing.assert_close(a,net(padded,valid),atol=1e-6,rtol=0)

    def test_all_plane_gradients(self):
        for arm in ARMS:
            net=make_model(arm).eval()
            x=fixture(arm).x[:1].requires_grad_(True)
            grad=torch.autograd.grad(net(x).sum(),x)[0][:,0]
            active=torch.nonzero(grad.abs().sum((0,2,3))).flatten().tolist()
            self.assertEqual(active,list(SPARSE) if arm=='A' else list(range(x.shape[2])))

    def test_spatial_consistency_in_augmentation(self):
        z = torch.zeros(1,10,64,64,64)
        z[:,1:,4:60,4:60,4:60]=torch.rand(1,1,56,56,56)
        for seed in SEEDS:
            aug=augment(z,'E',torch.Generator().manual_seed(seed))
            self.assertTrue(torch.equal(aug[:,1],aug[:,9]))
            torch.testing.assert_close(aug[:,1].sum(),z[:,1].sum())
            self.assertFalse(aug[:,1,:2].any())
            self.assertFalse(aug[:,1,-2:].any())

    def test_synthetic_optimizer_and_fold_isolation(self):
        for arm in ARMS:
            data=fixture(arm)
            net,r=run_fit(data,101,0,epochs=1)
            self.assertFalse(set(r['training_ids']) & set(r['excluded_ids']))
            self.assertEqual(len(r['excluded_logits']),2)
            self.assertTrue(np.isfinite(r['excluded_logits']).all())
            data.folds=None
            with self.assertRaises(ValueError):
                run_fit(data,101,0,epochs=1)


if __name__=='__main__':
    unittest.main()
