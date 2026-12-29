"""Compare the full integer bootstrap distribution with direct enumeration."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import ceil
import unittest

from cortex.study.paired_finite import exact_difference, sample_sums


def enumerate_interval(a, b, views):
    x = [Fraction(sum(v), len(a)) for v in product(a, repeat=len(a))]
    y = [Fraction(sum(v), len(b)) for v in product(b, repeat=len(b))]
    z = sorted((u+v)/(2*views) for u,v in product(x,y))
    return dict(point=sum(z)/len(z), low=z[ceil(len(z)/40)-1],
                high=z[ceil(39*len(z)/40)-1], support=len(set(z)), draws=len(z))


class FiniteDistribution(unittest.TestCase):
    def test_counts(self):
        for n in range(1, 5):
            for a in product((-1,0,1), repeat=n):
                self.assertEqual(sample_sums(a), Counter(map(sum,product(a,repeat=n))))

    def test_exhaustive(self):
        for a in product((-1,0,1),repeat=2):
            for b in product((-1,0,1),repeat=3):
                self.assertEqual(exact_difference(a,b),enumerate_interval(a,b,1))

    def test_perturbations_are_linked(self):
        a,b=[-3,1,2],[-1,2]
        self.assertEqual(exact_difference(a,b,3),enumerate_interval(a,b,3))
        self.assertEqual(exact_difference([3],[-1],3)['point'], Fraction(1,3))

    def test_uniform(self):
        r=exact_difference([0]*11,[0]*21)
        self.assertEqual(r,dict(low=0,high=0,point=0,support=1,draws=11**11*21**21))
        self.assertEqual(exact_difference([-1]*4,[1]*7)['point'],0)

    def test_monotone_cut(self):
        reference=exact_difference([1,1,-1,0],[0,0,1])
        reverse=exact_difference([-1,-1,1,0],[0,0,-1])
        self.assertEqual(reverse['low'],-reference['high'])
        self.assertEqual(reverse['high'],-reference['low'])

    def test_invalid(self):
        for a,b,k in [([], [1], 1), ([0], [0]*65, 1), ([1.], [0], 1), ([1], [2], 1),
                      ([1], [-4], 3), ([True], [0], 1), ([1], [0], True), ([1], [1], 0)]:
            with self.assertRaises(ValueError):
                exact_difference(a,b,k)
