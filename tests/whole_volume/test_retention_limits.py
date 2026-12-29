"""Numerical controls for a fixed-region Grad-CAM retention experiment."""
import unittest
from fractions import Fraction
from itertools import product
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from cortex.study import retention_limits as limits


def direct(table):
    """Epigraph LP with one nonnegative variable per observed MRI position."""
    n = table.shape[1]
    result = linprog(np.r_[np.zeros(8),np.ones(n)],
                     A_ub=np.column_stack([table[1:].T,-np.eye(n)]),b_ub=-table[0],
                     bounds=[(0.,1.)]*8+[(0.,None)]*n,method='highs-ipm',
                     options={'primal_feasibility_tolerance':1e-9,
                              'dual_feasibility_tolerance':1e-9})
    if not result.success:
        raise ValueError('Independent calculation failed')
    return result.fun


class Retention(unittest.TestCase):
    def fixed(self,t,goal):
        s = limits.solve(t)
        self.assertLessEqual(s['gap'],1.e-6)
        self.assertLessEqual(s['lower'],goal)
        self.assertGreaterEqual(s['upper'],goal)
        self.assertLessEqual(s['individual'],goal)
        self.assertAlmostEqual(limits.retained(t,s['choice']),goal,delta=1.e-6)
        return s

    def test_endpoints(self):
        for bias in (-1.,0.,1.):
            t = np.zeros((9,7))
            t[0] = bias
            self.fixed(t,max(0.,7*bias))
        t = np.zeros((9,2))
        t[:3] = [[3,2],[-2,0],[0,4]]
        s = self.fixed(t,3.)
        self.assertEqual(s['choice'][:2],[1.,0.])

    def test_corners_can_all_be_wrong(self):
        # Constant 1 plus |u_0 - 3/8|. None of the 256 corners is optimal.
        t = np.zeros((9,3))
        t[:2] = [[1.,-.375,.375],[0.,1.,-1.]]
        candidates = [limits.retained(t,u) for u in product([0.,1.],repeat=8)]
        self.assertEqual(min(candidates),1.375)
        self.assertAlmostEqual(self.fixed(t,1.)['choice'][0],.375)

    def test_incompatible_individual_minima(self):
        # A different reference for every position yields a spurious zero.
        t = np.zeros((9,2))
        t[:2] = [[1.,0.],[-1.,1.]]
        self.assertEqual(self.fixed(t,1.)['individual'],0.)
        self.assertTrue(all(limits.retained(t,np.full(8,k))==1. for k in (0.,.25,.5,.75,1.)))

    def test_direct_program(self):
        rng = np.random.default_rng(782)
        for n in (1,3,12,29,72):
            for _ in range(5):
                t = rng.normal(size=(9,n))/n
                ref = direct(t)
                s = limits.solve(t)
                self.assertLessEqual(s['lower'],ref+1.e-8)
                self.assertLessEqual(ref,s['upper']+1.e-8)
                self.assertLessEqual(s['gap'],limits.WIDTH)
                self.assertGreaterEqual(s['achieved']+1.e-8,ref)
                self.assertAlmostEqual(limits.retained(t,s['choice']),s['achieved'],places=13)

    def test_exact_rational_bounds(self):
        # Verify both outward directions on stored binary64 terms without
        # relying on any continuous optimizer or floating point reductions.
        rng = np.random.default_rng(167)
        for n in (1,2,5,9,14,33):
            for _ in range(5):
                z = np.ldexp(rng.normal(size=(9,n)),rng.integers(-45,45,(9,n)))
                z[0] = abs(z[0])+np.sum(abs(z[1:]),axis=0)
                w = rng.random(8)
                q = rng.random(n)
                zq = [[Fraction(v) for v in row] for row in z]
                row = [sum(a*Fraction(b) for a,b in zip(r,q,strict=True)) for r in zq]
                lo = max(0,row[0]+sum(min(0,c) for c in row[1:]))
                hi = sum(max(0,sum(a*Fraction(b) for a,b in zip(col,np.r_[1.,w],strict=True)))
                         for col in zip(*zq,strict=True))
                r = limits.enclose(z,w,q)
                self.assertLessEqual(Fraction(r['lower']),lo)
                self.assertGreaterEqual(Fraction(r['upper']),hi)
                self.assertGreaterEqual(Fraction(r['gap']),Fraction(r['upper'])-Fraction(r['lower']))

    def test_exact_cancellation(self):
        parts = np.array([1.e16,1.,-1.e16,2.**-100])
        exact = sum(Fraction(v) for v in parts)
        self.assertLessEqual(Fraction(limits.total(parts,-np.inf)),exact)
        self.assertGreaterEqual(Fraction(limits.total(parts,np.inf)),exact)
        z = np.zeros((9,4))
        z[0] = parts
        self.assertLessEqual(limits.enclose(z,np.zeros(8),np.ones(4))['lower'],exact)

    def test_reject_bad_tables_and_bounds(self):
        t = np.ones((9,2))
        w,q = np.ones(8),np.ones(2)
        for bad in (np.zeros((9,0)),t.T,t.ravel(),t*np.nan,t*np.inf,t[:7]):
            with self.assertRaises(ValueError):
                limits.solve(bad)
        for a,b in [(w+1.,q),(w,-q),(w,np.ones(3)),(w[1:],q),(w*np.nan,q),(w,q*np.nan)]:
            with self.assertRaises(ValueError):
                limits.enclose(t,a,b)
        with self.assertRaises(ValueError):
            limits.solve(t,limit=0)

    def test_fail_closed_on_gap_and_status(self):
        z = np.random.default_rng(123).normal(size=(9,67))
        with self.assertRaisesRegex(ValueError,'Insufficient precision'):
            limits.solve(z,limit=1)
        with patch.object(limits,'linprog') as method:
            method.return_value.success = False
            with self.assertRaisesRegex(ValueError,'candidate'):
                limits.solve(z)

    def test_solver_objective_is_ignored(self):
        t = np.zeros((9,2))
        t[:2] = [[-.7,.7],[1.,-1.]]
        def fake(*args,**kwargs):
            r = linprog(*args,**kwargs)
            r.fun = -1.e6
            return r
        with patch.object(limits,'linprog',fake):
            self.assertAlmostEqual(self.fixed(t,0.)['choice'][0],.7)


if __name__=='__main__':
    unittest.main()
