import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from cortex.networks import ARMS, SEEDS, SPARSE, make_model
from cortex.inference import Ensemble, to_grid, sha, Explanation
from cortex.study.freeze import choose, control_fit
from cortex.study.fit import split_folds

CAL = dict(slope=.8,offset=-.18,threshold=.23)


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_gradient_target_and_native_geometry(self):
        for arm in ARMS:
            torch.manual_seed(5)
            nets=[make_model(arm) for _ in SEEDS]
            ensemble=Ensemble(arm,nets,CAL)
            dim=64 if arm=='A' else 16
            x=torch.rand(1,10 if arm=='E' else 1,dim,16,16)
            p,raw=ensemble.predict(x)
            layer=ensemble.explain(x)
            self.assertLessEqual(layer.error,1e-6)
            self.assertAlmostEqual(float(p[0]),layer.probability,places=6)
            self.assertEqual(layer.called_ad,p[0]>=CAL['threshold'])
            self.assertTrue(np.allclose(layer.signed,layer.components.sum(0)))
            self.assertTrue(np.allclose(layer.target('AD')-layer.target('CN'),layer.signed))
            self.assertEqual(layer.signed.shape,(dim,16,16))
            if arm=='A':
                nonzero=np.where(np.abs(layer.signed).sum((1,2))>0)[0]
                self.assertEqual(nonzero.tolist(),list(SPARSE))
            self.assertTrue(all(param.grad is None for net in nets for param in net.parameters()))

    def test_spatial_centers(self):
        act=torch.zeros(1,1,16,16,16)
        act[0,0,9,2,6]=1
        m=to_grid('D',act,torch.ones_like(act),(64,)*3)
        p=torch.nonzero(m==m.max()).float().mean(0)
        torch.testing.assert_close(p,torch.tensor([37.5,9.5,25.5]))

    def test_triplanar_inverse(self):
        for j in range(3):
            h=torch.zeros((1,3*16,1,16,16))
            k,i,l=[(7,4,12),(4,7,12),(12,7,4)][j]
            h[0,16*j+k,0,i,l]=1
            out=to_grid('C',h,torch.ones_like(h),(16,)*3)
            self.assertEqual(torch.nonzero(out).tolist(),[[7,4,12]])

    def test_verified_bundle_and_blank_map(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fake.pt'
            torch.save(dict(arm='D',seeds=SEEDS,version='WHV-P1',calibration=CAL,
                            weights=[make_model('D').state_dict() for _ in SEEDS]),p)
            self.assertEqual(Ensemble.load(p,sha(p)).arm,'D')
            with self.assertRaises(ValueError):
                Ensemble.load(p,'0'*64)
        d=Explanation(.5,.7,False,[],np.zeros((4,4,4)),np.zeros(3),(4,4,4),0.)
        self.assertIsNone(d.display(np.ones((4,4,4))))

    def test_selection_and_shortcut_record(self):
        def record(a,b):
            return {'results':{'balanced_accuracy':a,'brier':b}}
        self.assertEqual(choose({'D':record(.7,.16),'E':record(.7,.15)}),'E')
        self.assertEqual(choose({'D':record(.7,.15),'E':record(.7,.15)}),'D')
        self.assertEqual(choose({'D':record(.9,.25),'E':record(.7,.15)}),'D')
        y=np.array([0,1]*16)
        x=np.c_[np.random.default_rng(71).normal(size=32),np.ones(32)]
        self.assertEqual(len(control_fit(x,y,split_folds(y))['oof']),len(y))
