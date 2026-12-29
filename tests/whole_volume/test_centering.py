"""Analytic validation of E with sealed and explicitly transformed terminal features."""
import unittest
import numpy as np
import torch
import torch.nn.functional as F
from cortex.study import centering as audit
from cortex import networks,inference


class TerminalFeatures(unittest.TestCase):
    def example(self):
        torch.manual_seed(2242)
        x = torch.randn(1,10,16,16,16)
        x[:,1] = (x[:,1]>.1).float()
        x[:,2:] = .10*torch.rand_like(x[:,2:])*x[:,1:2]
        models = [networks.make_model('E').eval() for _ in range(3)]
        with torch.no_grad():
            for model in models:
                model.regional.weight.copy_(torch.linspace(-.25,.35,8))
                model.centre.copy_(torch.linspace(.04,.07,8))
                model.spread.copy_(torch.linspace(.025,.04,8))
        return x,models,dict(slope=.77,offset=-.11,threshold=.42)

    def test_convolution_pool_and_centers(self):
        torch.manual_seed(517)
        x = torch.randn(3,12,8,16,dtype=torch.double)
        w = torch.randn(5,3,3,3,3,dtype=torch.double)
        np.testing.assert_allclose(audit.conv(x.numpy(),w.numpy()),
                                   F.conv3d(x[None],w,padding=1)[0].numpy(),atol=1e-12)
        np.testing.assert_allclose(audit.pool(x.numpy(),2),F.avg_pool3d(x,2).numpy(),atol=1e-13)
        y = torch.randn(2,4,3,dtype=torch.double)
        np.testing.assert_allclose(audit.interpolate(y.numpy()),
                         F.interpolate(y[None,None],scale_factor=4,mode='trilinear',
                                       align_corners=False)[0,0].numpy(),atol=1e-13)

    def test_signed_map_and_every_reference_call(self):
        x,models,cal = self.example()
        net = inference.Ensemble('E',models,cal)
        orig = net.explain(x)
        result = audit.replay(x.numpy()[0],audit.weights(models),cal)
        np.testing.assert_allclose(result['logits'],orig.raw,atol=2e-6)
        self.assertAlmostEqual(result['score'],orig.probability,places=6)
        np.testing.assert_allclose(result['maps']['original'],orig.signed,atol=1e-7)
        self.assertLess(result['identity'],1e-12)
        measures = audit.compare(result,x[0,1].numpy()>0.)
        self.assertAlmostEqual(measures['uniform_rank'],1.,places=10)
        self.assertLess(measures['foreground_rank'],1.)
        self.assertGreater(measures['opposite'],0)

    def test_alternative_gradient_graphs(self):
        # Explicitly change the terminal representation in an independent graph.
        # The logits agree for every supplied input. The maps need not agree.
        x,models,cal = self.example()
        reference = audit.replay(x.numpy()[0],audit.weights(models),cal)
        for branch in ('uniform','foreground'):
            logits,fields = [],[]
            occupied = F.avg_pool3d(x[:,1:2],4)
            g = torch.ones_like(occupied) if branch=='uniform' else occupied/occupied.mean()
            for model in models:
                value,original = model(x.requires_grad_(),capture=True)
                centered = original[:,20:]-g*model.centre.reshape(1,8,1,1,1)
                shifted = torch.cat([original[:,:20],centered],axis=1)
                means = shifted.mean((2,3,4))
                new = model.fc(means[:,:20])+model.regional(means[:,20:]/model.spread)
                torch.testing.assert_close(new[:,0],value,atol=2e-6,rtol=0)
                fields.append(shifted)
                logits.append(new[:,0])
            p = networks.score(logits,cal['slope'],cal['offset'])
            grads = torch.autograd.grad(p[0],fields)
            cam = sum(inference.to_grid('E',v,g,x.shape[-3:]) for v,g in zip(fields,grads))
            np.testing.assert_allclose(reference['maps'][branch],cam.detach().numpy(),atol=1.e-7)

    def test_blanks_and_ties(self):
        maps = {k:np.zeros((4,4,4)) for k in ('original',*audit.BRANCHES)}
        v = dict(maps=maps,terms=np.array([-1.,0.,2.,3.]),raw=np.array([1.,1.,1e-7,-4.]))
        r = audit.compare(v,np.ones((4,4,4),bool))
        self.assertEqual(r['opposite'],2)
        self.assertEqual(r['terms'],2)
        self.assertEqual(r['positive_hidden'],1)
        self.assertIsNone(r['foreground_dice'])
        self.assertIsNone(r['regional_mass_share'])
        self.assertEqual(r['original_eligible'],0)

    def test_stop_on_numeric_fault_or_changed_class(self):
        audit.verify(audit.TOL,True)
        with self.assertRaises(ValueError):
            audit.verify(audit.TOL,False)
        for key in audit.TOL:
            for e in (-1.,2*audit.TOL[key],np.nan):
                with self.assertRaises(ValueError):
                    audit.verify({**audit.TOL,key:e},True)
