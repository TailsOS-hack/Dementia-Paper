"""Synthetic identities for the post hoc axial-pooling decomposition."""
import unittest
from itertools import combinations
import numpy as np
import torch
from cortex import networks
from cortex.study import pooling as p,paired_stats


class Axial(unittest.TestCase):
    def test_logit_replay_and_sparse_complement(self):
        torch.manual_seed(13)
        x = torch.randn(3,1,64,16,16)
        a = networks.make_model('A').eval()
        b = networks.make_model('B').eval()
        b.load_state_dict(a.state_dict())
        z = p.plane_scores(a,x)
        r = p.pool(z,np.ones_like(z))
        with torch.no_grad():
            np.testing.assert_allclose(r['9'],a(x).numpy(),atol=5e-7)
            np.testing.assert_allclose(r['64'],b(x).numpy(),atol=5e-7)
            x[:,:,2] *= -1
            np.testing.assert_allclose(a(x).numpy(),r['9'],atol=5e-7)
            diff = p.plane_scores(a,x)-z
            self.assertTrue((np.abs(diff[:,2])>1e-7).all())
            np.testing.assert_array_equal(np.delete(diff,2,axis=1),0)
        with self.assertRaises(ValueError):
            p.plane_scores(a.train(),x)

    def test_empty_nonempty_and_weighted(self):
        v = np.arange(64)[None,:]
        m = np.zeros_like(v,dtype='d')
        m[0,0],m[0,60] = 1,2
        r = p.pool(v,m)
        self.assertEqual(r['64'][0],31.5)
        self.assertEqual(r['nonempty'][0],30.)
        self.assertEqual(r['area'][0],40.)
        self.assertEqual(r['9'][0],31.)
        for bad in (m*0,-m,np.full_like(m,np.nan),m[:,:60]):
            with self.assertRaises(ValueError):
                p.pool(v,bad)
        for bad in (np.full_like(m,np.inf),v[:,:35]):
            with self.assertRaises(ValueError):
                p.pool(bad,m)

    def test_pair_components_and_interaction(self):
        y = np.array([1,1,1,0,0])
        g = paired_stats.draws(y,reps=100)
        result = p.decompose([0]*5,[1]*5,[0]*5,[1,1,1,0,0],g)
        self.assertEqual(result['total']['mean'],.5)
        self.assertEqual(result['pooling']['mean'],.75)
        self.assertEqual(result['training']['mean'],-.25)
        self.assertEqual(result['interaction']['mean'],-.5)
        with self.assertRaises(ValueError):
            p.decompose([0]*5,[1]*5,[1]*5,[1,1,1,0,np.nan],g)

    def test_swap_symmetry_and_missing(self):
        y = np.tile([0,1],8)
        t = np.full(len(y),.5)
        sp = (y*.6+.2,t)
        wide = (y*.1+.6,t)
        values = dict(A9=sp,A64=wide,B9=sp,B64=wide,Aarea=None)
        r = p.report(y,values,reps=99)
        self.assertEqual(r['components']['training']['mean'],0)
        self.assertEqual(r['components']['pooling']['mean'],-.5)
        self.assertEqual(r['within']['A64']['changes'],8)
        self.assertTrue(r['models']['A64']['collapsed'])
        self.assertIsNone(r['models']['Aarea'])
        values['A64'] = None
        self.assertIsNone(p.report(y,values,reps=99)['components'])

    def test_recalibration_excludes_outer_fold(self):
        y = np.tile([0,1,1,0,0,1],4)
        roles = np.repeat(np.arange(4),6)
        z = y*.7+np.linspace(-1.,1.,len(y))
        inner = {pair:np.where(np.isin(roles,pair),z+.2,np.nan) for pair in combinations(range(4),2)}
        a,v = p.recalibrate(y,roles,z,inner,z[:4])
        flip = np.where(roles==1,1-y,y)
        b,u = p.recalibrate(flip,roles,z,inner,z[:4])
        for base,alt in zip(a,b):
            np.testing.assert_array_equal(base[roles==1],alt[roles==1])
        self.assertGreater(abs(v[0]-u[0]).max(),1e-7)
        flat = {pair:np.where(np.isin(roles,pair),0.,np.nan) for pair in inner}
        self.assertEqual(p.recalibrate(y,roles,z*0,flat,z[:4]),(None,None))
        inner[0,1][roles==3] = 2.
        with self.assertRaises(ValueError):
            p.recalibrate(y,roles,z,inner,z[:4])

    def test_sealed_calls_and_tolerance(self):
        z = np.zeros(8)
        cal = dict(threshold=.5,slope=1.,offset=0.)
        f = {str(i):dict(calibration=cal) for i in range(4)}
        m = dict(probability=[.5]*8,thresholds=[.5]*8,folds=f)
        lock = dict(roles=list(range(4))*2,models={'A':m})
        proof = dict(arms={'A':dict(calibration=cal)})
        old = dict(models={'A':dict(probabilities=[.5]*2)})
        self.assertEqual(p.apply('A','9',z,z[:2],proof,lock,old)[2],0.)
        for err in (-1e-8,1e-3):
            with self.assertRaises(ValueError):
                p.apply('A','9',z+err,z[:2],proof,lock,old)
