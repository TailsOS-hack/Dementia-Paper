"""Independent direct program and tissue redistribution on artificial inputs."""
import unittest
import numpy as np

from cortex.study import retention_audit as audit,retention_limits as cut


class DirectAudit(unittest.TestCase):
    def test_dual_against_bounds(self):
        rng = np.random.default_rng(166)
        for n in (1,3,7,29,333):
            for j in range(5):
                t = rng.normal(size=(9,n))/n
                t[0] -= .3*t[1:].sum(0)
                if j==0:
                    t[1] = 0.
                expected = audit.dual(t)
                solution = cut.solve(t)
                self.assertLessEqual(solution['lower'],expected['minimum']+1e-8)
                self.assertGreaterEqual(solution['upper'],expected['minimum']-1e-8)
                self.assertAlmostEqual(expected['lo'],expected['hi'],delta=1e-7)

    def test_ties_boundaries_and_unknowns(self):
        t = np.zeros((9,4))
        self.assertEqual(audit.dual(t)['minimum'],0.)
        t[:3] = [[1,0,.75,-.75],[-1,1,0,0],[0,0,-1,1]]
        self.assertAlmostEqual(audit.dual(t)['minimum'],1.)
        t[0] = np.nan
        with self.assertRaises(ValueError):
            audit.dual(t)

    def test_equal_occupancy_and_absent_channel(self):
        x = np.ones((10,12,12,12))
        x[2] = 0.
        f = np.arange(12**3,dtype='d').reshape((12,12,12))
        record = dict(maps=dict(original=f,foreground=.25*f),score=.6)
        for sgn in (1,-1):
            r = dict(record,maps={k:v*sgn for k,v in record['maps'].items()})
            z = audit.terms(r,x,sgn,np.ones(8),dict(slope=.71))
            self.assertEqual(z.shape,(9,173))
            self.assertAlmostEqual(z[0].sum(),.25)
            np.testing.assert_equal(z[1:],0.)
        with self.assertRaises(ValueError):
            audit.terms(record,x,-1,np.ones(8),dict(slope=.71))


if __name__=='__main__':
    unittest.main()
