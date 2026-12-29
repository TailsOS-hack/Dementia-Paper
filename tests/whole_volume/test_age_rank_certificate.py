"""Only artificial training examples, solver outputs and integer grids."""
from fractions import Fraction
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit

from cortex.study import age_rank_certificate as audit


class TestAgeCertificate(unittest.TestCase):
    def setUp(self):
        self.decades=np.array([[72],[48],[40],[80],[50],[70]],dtype=float)
        self.y=np.array([1,0,1,1,0,0])
        self.l=lambda: audit.certificate(self.decades,self.y,0,1)
        self.group=np.r_[1,0,[1]*20,[0]*10]
        self.full=np.r_[73.,48.,[65.]*30][:,None]
        self.target=audit.intercept(20,10)
        self.verify=lambda:audit.verify_age(self.full,self.group,0,1)

    def test_enumerate_independent_fractions(self):
        # A case-control pair held out from an unbalanced training group.
        labels=np.array([1,0,1,1,0,1,0])
        kinds=set()
        for z in product((35,64,81),repeat=7):
            left=Fraction(z[2]+z[3]+z[5],3)
            right=Fraction(z[4]+z[6],2)
            d=(left-right)*(z[0]-z[1])
            expected=1. if d>0 else 0. if d<0 else .5
            result=audit.certificate(np.array(z)[:,None],labels,0,1)
            self.assertEqual(result,dict(flat=left==right,same=z[0]==z[1],vote=expected,ad=3,cn=2))
            kinds.add((result['flat'],result['same'],result['vote']))
        self.assertEqual(len(kinds),5)

    def test_sign_matches_penalized_solution(self):
        rng=np.random.default_rng(80443)
        y=np.r_[1,0,np.repeat([0,1],[10,20])]
        for _ in range(200):
            x=rng.integers(18,90,(len(y),1)).astype(float)
            proof=audit.certificate(x,y,0,1)
            scores=audit.base.check.margins(x,y,0,1)
            if not proof['flat']:
                self.assertEqual((np.sign(scores[0]-scores[1])+1)/2,proof['vote'])
            else:
                self.assertLess(np.max(np.abs(scores-audit.intercept(20,10))),1.e-10)

    def test_flat_intercept(self):
        for p,q in [(20,10),(1,1),(1,9999),(42,45),(8011,1)]:
            b=audit.intercept(p,q)
            self.assertAlmostEqual((p+q)*expit(b)-p+b/100,0.,places=10)
            self.assertAlmostEqual(audit.intercept(q,p),-b,places=14)
        for pair in [(1,False),(0,14),(.4,1),(9999,2)]:
            with self.assertRaises(ValueError):
                audit.intercept(*pair)

    def test_balanced_classes_and_unsigned_data(self):
        data=self.decades.astype(np.uint16)
        self.assertEqual(audit.certificate(data,self.y,0,1),dict(vote=.5,flat=True,same=False,ad=2,cn=2))
        data[3,0]=79
        self.assertEqual(audit.certificate(data,self.y,0,1)['vote'],0.)
        data[[0,1]]=data[[1,0]]
        self.assertEqual(audit.certificate(data,self.y,0,1)['vote'],1.)
        data[:]=60
        self.assertEqual(audit.certificate(data,self.y,0,1)['vote'],.5)

    def test_flat_raw_newton_roundoff_is_visible(self):
        self.assertTrue(self.l()['flat'])
        with patch.object(audit.base.check,'margins',return_value=self.target+np.array([0.,np.spacing(1.)])):
            original,absolute,relative,row=self.verify()
            self.assertEqual(original,.5)
            self.assertEqual(row['alternative'],0.)
            self.assertTrue(row['mismatch'])
            self.assertEqual(row['gap'],np.spacing(1.))
            self.assertEqual(row['residual'],np.spacing(1.))
            self.assertEqual(absolute[0],0.)
            self.assertLess(relative[0],1.e-5)
            self.assertLess(relative[1],1.e-4)
            baseline=audit.base.paired_ranking.controls(self.full,self.group,(0,1))
            target=self.target+np.array([0.,np.spacing(1.)])
            self.assertEqual(absolute[1],np.max(np.abs(baseline-target)))

    def test_no_rounding_or_arbitrary_exceptions(self):
        with patch.object(audit.base,'explicit',return_value=np.array([1.e-20,0.])):
            with self.assertRaisesRegex(ValueError,'exact direction'):
                self.verify()
        with patch.object(audit.base.paired_ranking,'controls',return_value=np.array([0.,1.e-20])):
            with self.assertRaisesRegex(ValueError,'exact direction'):
                self.verify()
        with patch.object(audit.base.check,'margins',return_value=self.target+np.array([0.,2.e-10])):
            with self.assertRaisesRegex(ValueError,'unique constant'):
                self.verify()
        with patch.object(audit.base.check,'margins',return_value=np.array([0.,np.nan])):
            with self.assertRaises(ValueError):
                self.verify()
        self.full[1]=self.full[0]
        with patch.object(audit.base.check,'margins',return_value=self.target+np.array([0.,np.spacing(1.)])):
            with self.assertRaisesRegex(ValueError,'Unexplained'):
                self.verify()

    def test_bad_direction_never_repaired_for_real_slope(self):
        self.full[3]+=1
        self.assertFalse(audit.certificate(self.full,self.group,0,1)['flat'])
        with patch.object(audit.base.check,'margins',return_value=np.array([0.,0.])), \
             patch.object(audit.base,'explicit',return_value=np.array([1.e-23,0.])), \
             patch.object(audit.base.paired_ranking,'controls',return_value=np.array([1.e-23,0.])):
            with self.assertRaisesRegex(ValueError,'Unexplained'):
                self.verify()

    def test_reject_bad_inputs(self):
        x=self.decades
        for z in (x+.125,x+np.nan,-x,x+140,x.ravel(),np.repeat(x,2,1),x.astype(bool)):
            with self.assertRaises(ValueError):
                audit.certificate(z,self.y,0,1)
        for pair in [(0,0),(False,1),(1,0),(-1,1),(6,1),(0,.5)]:
            with self.assertRaises(ValueError):
                audit.certificate(x,self.y,*pair)
        with self.assertRaises(ValueError):
            audit.certificate(x,np.array([1,0,1,1,1,1]),0,1)

    def test_margin_bounds_unchanged(self):
        with patch.object(audit.base,'explicit',return_value=np.repeat(self.target+.00002,2)):
            with self.assertRaisesRegex(ValueError,'materially'):
                self.verify()
        with patch.object(audit.base.check,'margins',return_value=np.repeat(self.target+.0002,2)):
            with self.assertRaisesRegex(ValueError,'materially'):
                self.verify()

    def test_training_ages_vary_but_group_means_agree(self):
        self.full[2:22]=np.tile([53.,77.],10)[:,None]
        self.full[22:]=np.tile([44.,86.],5)[:,None]
        proof=audit.certificate(self.full,self.group,0,1)
        self.assertEqual(proof['vote'],.5)
        self.assertTrue(proof['flat'])
        self.assertFalse(proof['same'])
        expected=audit.intercept(20,10)
        scores=audit.base.check.margins(self.full,self.group,0,1)
        self.assertLess(np.max(abs(scores-expected)),1.e-10)

    def test_reject_missing_control(self):
        with self.assertRaisesRegex(ValueError,'Wrong controls'):
            audit.checked_controls({},self.y,[0],[1])


if __name__=='__main__':
    unittest.main()
