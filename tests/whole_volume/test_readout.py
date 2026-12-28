"""Check the transparency panel independently on toy networks."""
import unittest
import numpy as np
import torch
from scipy.special import expit
from cortex.inference import Ensemble
from cortex.networks import make_model
from cortex.readout import explain_readout
from cortex.study.mechanism import branches


class TestReadout(unittest.TestCase):
    def test_contributions(self):
        torch.manual_seed(313)
        models=[make_model('E') for _ in range(3)]
        for model in models:
            model.regional.reset_parameters()
            model.centre.fill_(.11)
            model.spread.fill_(.08)
        net=Ensemble('E',models,dict(slope=.75,offset=.53,threshold=.6))
        x=np.random.default_rng(33).uniform(.1,1,(10,32,32,32)).astype('f')
        x[2:]*=.06
        score=float(net.predict(x)[0][0])
        results=explain_readout(net,x,score)
        self.assertIsNotNone(results)
        self.assertEqual(len(results['terms']),8)
        self.assertAlmostEqual(sum(r['value'] for r in results['terms']),results['regional'])
        self.assertAlmostEqual(expit(results['total']),score,places=6)
        self.assertAlmostEqual(results['total'],results['regional']+results['spatial']+results['offset'])
        self.assertTrue(np.allclose(np.r_[results['spatial'],[t['value'] for t in results['terms']]],
                                    branches(net,x)[0]*net.slope,atol=1e-6))
        self.assertIsNone(explain_readout(net,x,score+.2))

    def test_requires_anatomical_branch(self):
        self.assertIsNone(explain_readout(make_model('D'),None,None))


if __name__=='__main__':
    unittest.main()
