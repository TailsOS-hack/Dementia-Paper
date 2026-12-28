"""Numerical checks for source-plane intensity sensitivity. All data synthetic."""
import unittest
import numpy as np
import torch

from cortex.geometry import Projector, axis_matrix
from cortex.inference import Ensemble
from cortex.networks import SPARSE, make_model
from cortex.sensitivity import intensity_gradient, profile


class NativeSensitivity(unittest.TestCase):
    def test_adjoint_with_impulses(self):
        rng = np.random.default_rng(581)
        axis = np.array([[0.,-.7,0.],[0.,0.,1.1],[-.9,0.,0.]])
        theta = .37
        oblique = np.array([[np.cos(theta),0,np.sin(theta)],[0,1.,0],
                            [-np.sin(theta),0,np.cos(theta)]]) @ axis
        for rotation in (np.eye(3),axis,oblique):
            transform = np.eye(4)
            transform[:3,:3] = rotation
            dims = (7,9,6)
            grid = axis_matrix([-12.15,-13.6,-13.3],2.4)
            project = Projector(dims,transform,grid,(12,13,14))
            mask = np.zeros(dims,bool)
            for z in range(1,6):
                mask[z,z+2,2] = True
            project.support(mask)
            g = rng.normal(size=project.target).astype('f')
            trace = profile(project, g, mask, project.push(mask))
            expected = []
            for i in range(7):
                impulse = np.zeros(dims,dtype='f')
                impulse[i] = mask[i]
                expected.append(abs(float((g * project.push(impulse)).sum(dtype='d'))))
            np.testing.assert_allclose(trace['shares'],expected/np.sum(expected),rtol=1e-5,atol=2e-7)
            self.assertAlmostEqual(trace['total'],np.sum(expected),places=6)
            self.assertEqual((trace['active'],trace['brain'],trace['acquired']),(5,5,7))

    def test_zero_and_mismatch(self):
        p = Projector((6,5,4),np.eye(4),np.eye(4),(6,5,4))
        mask = np.ones(p.shape,bool)
        x = p.push(mask)
        out = profile(p,x*0,mask,x)
        self.assertIsNone(out['frames_for_90'])
        self.assertEqual(out['active'],0)
        with self.assertRaises(ValueError):
            profile(p,x,mask,x*0)
        with self.assertRaises(ValueError):
            profile(p,x*np.nan,mask,x)

    def test_intensity_and_sparse_support(self):
        rng = np.random.default_rng(713)
        torch.manual_seed(971)
        torch.set_num_threads(2)
        for arm in ('A','E'):
            x = rng.uniform(.1,.9,(10 if arm=='E' else 1,64,16,16)).astype('f')
            net = Ensemble(arm,[make_model(arm) for _ in range(3)],
                           dict(slope=1.3,offset=.2,threshold=.3))
            p = net.predict(x)[0].item()
            g = intensity_gradient(net,x,p)
            if arm == 'A':
                self.assertEqual(list(np.flatnonzero(np.abs(g).sum((1,2)))), list(SPARSE))
            with self.assertRaises(ValueError):
                intensity_gradient(net,x,p+.01)
            # Only the direct image channel changes. Hold all labels fixed.
            delta = np.zeros_like(x)
            delta[0] = np.sign(g)
            h = .0005
            first = np.abs(g).sum(dtype='d')
            difference = (net.predict(x+h*delta)[0].item()-net.predict(x-h*delta)[0].item())/(2*h)
            self.assertGreater(first,0.)
            self.assertAlmostEqual(first,difference,delta=first*.005+.00015)


if __name__ == '__main__':
    unittest.main()
