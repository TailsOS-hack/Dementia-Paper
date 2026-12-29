"""Synthetic fixed-site recruitment bounds. No study records or site identifiers."""
from fractions import Fraction
import math
import unittest

from scipy.stats import binom
from cortex.study import site_capacity as study
from research.dementia_round3.statistics import exact_interval


def threshold(n):
    def passes(k):
        return k/n>=.85 and exact_interval(k,n)[0]>=.80
    if not passes(n):
        return None
    l,h = 0,n
    while h-l>1:
        k = (l+h)//2
        if passes(k):
            h=k
        else:
            l=k
    return h


def direct(n,p):
    k = threshold(n)
    return binom.sf(k-1,n,p) if k is not None else 0.


class Feasibility(unittest.TestCase):
    def test_matches_existing_rule(self):
        self.assertIsNone(study.needed(0))
        for n in [*range(1,101),117,126,170,200,236,299,301,499,790,1000]:
            self.assertEqual(study.needed(n),threshold(n))
        self.assertEqual(study.needed(17),17)
        self.assertEqual(study.needed(30),29)
        self.assertEqual(study.needed(100),89)
        self.assertEqual(study.needed(500),425)

    def test_exact_probability(self):
        for p in (0,.333,.8,.84,.9,.915,.96,1):
            for n in [10,16,17,45,74,89,121,175,222]:
                self.assertAlmostEqual(float(study.probability(n,p)),direct(n,p),places=12)
        self.assertEqual(study.probability(17,'0.9'),Fraction(9,10)**17)

    def test_against_all_allocations(self):
        for r in (.825,.92):
            a = [0.]+[direct(i,r) for i in range(1,94)]
            for total in [5,33,34,43,67,85,93]:
                pairs = [(a[i],a[j]) for i in range(1,total) for j in range(1,total-i+1)]
                free,ind = study.ceiling(total,r)
                self.assertAlmostEqual(max(min(l,h) for l,h in pairs),float(free),places=13)
                self.assertAlmostEqual(max(l*h for l,h in pairs),float(ind),places=13)

    def test_no_monotonicity_of_fixed_size(self):
        self.assertGreater(study.probability(17,'.9'),study.probability(18,'.9'))
        s = [study.ceiling(i,'.9') for i in range(28,53)]
        for a,b in zip(s,s[1:]):
            self.assertGreaterEqual(b[0],a[0])
            self.assertGreaterEqual(b[1],a[1])

    def test_coverage_and_missing(self):
        self.assertEqual(study.scenario(110,0,1,1)['independent_all'],0.)
        self.assertEqual(study.scenario(33,50,1,1)['any_dependence'],0.)
        self.assertEqual(study.scenario(34,34,1,1)['independent_all'],1.)
        data = study.scenario(58,77,.95,.90)
        self.assertEqual(data['unconditional'],.855)
        for k in ['independent_ad','independent_cn','independent_all','any_dependence']:
            self.assertEqual(data[k],study.scenario(58,77,1,.855)[k])
        self.assertLess(data['independent_all'],data['any_dependence'])

    def test_invalid_inputs(self):
        for p in [None,'nan',math.inf,False,-1.e-9,1.0001]:
            with self.assertRaises(ValueError):
                study.scenario(17,17,p,1)
        for n in [1.2,-1,True,None]:
            with self.assertRaises(ValueError):
                study.needed(n)
            with self.assertRaises(ValueError):
                study.ceiling(n,.95)

    def test_examples(self):
        examples = study.examples()
        self.assertEqual(len(examples['bounds']),12)
        for s in examples['bounds']:
            self.assertTrue(0.<=s['independent_all']<=s['any_dependence']<=1.)
            self.assertAlmostEqual(s['independent_ad']*s['independent_cn'],s['independent_all'])
        self.assertEqual(study.examples(),examples)


if __name__=='__main__':
    unittest.main()
