"""Artificial score arrays only. Include exact checks on both resampling programs."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from cortex.study import (center_statistics, center_audit, rank_resampling as stats,
                          rank_endpoint_report as report, rank_endpoint_audit as verify)


def enumerate_variance(matrix):
    # Resample row IDs and column IDs explicitly. No cell is treated as an independent person.
    m, n = matrix.shape
    x = []
    for rows in product(range(m), repeat=m):
        for columns in product(range(n), repeat=n):
            x.append(Fraction(sum(int(matrix[i, j]) for i in rows for j in columns), 2*m*n))
    return sum(z*z for z in x)/len(x) - (sum(x)/len(x))**2


def example(y, x, z, seed=491, n=733):
    y, x, z = np.array(y), np.asarray(x, float), np.asarray(z, float)
    w = center_statistics.counts(y, seed, n)
    u = center_audit.weights(y, seed, n)
    a = stats.paired(y, x, z, w)
    b = verify.rebuilt(y, x, z, u)
    np.testing.assert_array_equal(w, u.T)
    np.testing.assert_array_equal(a.lower, b['lower'])
    np.testing.assert_array_equal(a.upper, b['upper'])
    assert b['lower_var'] == a.low_var and b['upper_var'] == a.high_var
    verify.verify_group([b], stats.aggregate([a]))
    return a, b


class ResamplingTests(unittest.TestCase):
    def test_exact_enumerations(self):
        for vals in product((-2, -1, 0, 1, 2), repeat=4):
            x = np.array(vals, int).reshape(2, 2)
            actual = enumerate_variance(x)
            self.assertEqual(stats.variance(x), actual)
            self.assertEqual(verify.second_moment(x), actual)
        for values in ([[2]], [[-1, 2, 2]], [[1], [0], [-1]],
                       [[1, -2], [2, 2], [0, 1]], [[-2, 2, -2], [2, -2, 0]]):
            x = np.array(values, int)
            with self.subTest(size=x.shape):
                self.assertEqual(stats.variance(x), enumerate_variance(x))
                self.assertEqual(verify.second_moment(x), enumerate_variance(x))
                self.assertEqual(stats.variance(x.T), stats.variance(x))

    def test_exact_ties_and_constants(self):
        for value in [-2, -1, 0, 1, 2]:
            with self.subTest(value=value):
                a = max(value, 0)
                b = max(-value, 0)
                levels = {0:-1, 1:0, 2:1}
                d, _ = example([0, 1, 1, 0], [0, levels[a], levels[a], 0],
                               [0, levels[b], levels[b], 0])
                self.assertEqual(d.low_var, 0)
                self.assertEqual(d.high_var, 0)
                r = stats.aggregate([d])
                self.assertEqual(r['metrics']['lower']['estimate'], value*.5)
                self.assertEqual(r['metrics']['lower']['interval'], [value*.5, value*.5])
                self.assertEqual(r['spans_zero'], 0 if value else 733)

    def test_missing_case_and_control(self):
        s = np.nan
        a, _ = example([1, 0, 1, 0, 1], [s, 2, 4, s, 2], [s, 3, 0, s, 3])
        self.assertEqual(a.pairs, 6)
        self.assertEqual(a.available[0], 2)
        self.assertEqual(a.observed[0], 2)
        self.assertEqual(a.lower[0], -6)
        self.assertEqual(a.upper[0], 10)
        summary = stats.aggregate([a])
        self.assertLess(summary['metrics']['observed']['valid'], 733)
        self.assertEqual(summary['metrics']['upper']['valid'], 733)

    def test_no_observable_pairs(self):
        nan = np.nan
        a, b = example([1, 0, 0, 1], [nan, 2, 4, nan], [nan, 0, 1, nan])
        r = stats.aggregate([a])
        self.assertEqual(r['metrics']['observed']['valid'], 0)
        self.assertIsNone(r['metrics']['observed']['interval'])
        self.assertIsNone(r['metrics']['observed']['estimate'])
        self.assertEqual(r['metrics']['lower']['interval'], [-1., -1.])
        self.assertEqual(r['metrics']['upper']['interval'], [1., 1.])
        self.assertEqual(r['spans_zero'], 733)
        verify.verify_group([b], r)

    def test_unavailable_group_never_disappears(self):
        s = np.nan
        a, b = example([1,0,1,0], [s,s,s,s], [s,s,s,s])
        c, d = example([0,1,1,0,1], [1,1,1,1,1], [4,1,1,4,1], seed=654)
        r = stats.aggregate((a,c))
        self.assertEqual(r['metrics']['observed']['valid'], 0)
        self.assertEqual(r['metrics']['lower']['estimate'], -.25)
        self.assertEqual(r['metrics']['upper']['estimate'], .75)
        verify.verify_group([b,d],r)

    def test_sign_exact_cancellation(self):
        a, b = example([0,1,1,0], [0,2,2,0], [1,0,0,1])
        c, d = example([0,0,1,1,0], [1,1,-2,-2,1], [-1,-1,1,1,-1], seed=492)
        r = stats.aggregate([a,c])
        self.assertEqual(r['spans_zero'], 733)
        self.assertEqual(r['negative']+r['positive'], 0)
        verify.verify_group([b,d],r)

    def test_nonuniform_ties_and_denominators(self):
        rng = np.random.default_rng(503)
        values, independent = [], []
        for i, (m,n) in enumerate([(21,11), (22,45), (107,75)]):
            y = rng.permutation([0]*n+[1]*m)
            a,b = rng.integers(-4, 9, size=(2, n+m)).astype(float)
            unusable = rng.random(n+m)<.14
            a[unusable] = b[unusable] = np.nan
            left,right = example(y,a,b,seed=12093+i,n=1253)
            swapped = stats.paired(y,b,a,center_statistics.counts(y,12093+i,1253))
            np.testing.assert_array_equal(left.lower, -swapped.upper)
            self.assertEqual(left.low_var, swapped.high_var)
            values.append(left)
            independent.append(right)
        verify.verify_group(independent, stats.aggregate(values))

    def test_invalid_inputs(self):
        v = np.array([1,0,0,1])
        w = center_statistics.counts(v,7,17)
        for y,x,z,weights in [(v,v[:2],v,w), (v,v,[np.nan,1,2,3],w), (v,v,[2,np.inf,3,0],w),
                              (v,v,v,w[:,:2]), (v,v,v,w[:1]), (v,v,v,w+1), (v,v,v,-w),
                              (v,v,v,w.astype(float)), (v*2,v,v,w), (v*0,v,v,w)]:
            with self.assertRaises(ValueError):
                stats.paired(y,x,z,weights)
        for bad in [[], [[3,0]], np.array([1]), [[.3,0.]]]:
            with self.assertRaises(ValueError):
                stats.variance(bad)
        for i in [0,6]:
            wrong=w.copy()
            wrong[i,0]+=1
            with self.assertRaises(ValueError):
                stats.paired(v,v,v,wrong)

    def test_inconsistent_derived_results(self):
        a,b = example([0,1,0,1], [2,1,2,4], [2,3,0,6])
        for r in [replace(a,lower=a.lower+1),replace(a,pairs=2),
                  replace(a,available=a.available[:-1]),replace(a,high_var=-1)]:
            with self.assertRaises(ValueError):
                stats.aggregate([r])
        with self.assertRaises(ValueError):
            stats.aggregate([])
        v = stats.aggregate([a])
        for k in ('positive','spans_zero','draws'):
            r = deepcopy(v)
            r[k]+=1
            with self.assertRaises(ValueError):
                verify.verify_group([b],r)
        for k in ('valid','sd','exact_sd','estimate','interval'):
            r=deepcopy(v)
            info=r['metrics']['lower']
            if k=='interval':
                info[k][1]+=0.003
            else:
                info[k]+=1
            with self.assertRaises(ValueError):
                verify.verify_group([b],r)

    def test_reproduces_observed_endpoint(self):
        y=np.array([1,0,0,1,1])
        z={k:np.arange(5,dtype=float) for k in report.ARMS}
        s=report.panel(y,z,8125,10000)
        result={k:stats.aggregate([v]) for k,v in s.items()}
        other={'contrasts':{k:dict(observed=0.,lower=0.,upper=0.) for k in result}}
        prior={'contrasts':{k:dict(auroc=dict(ci=[0.,0.],total=10000,valid=10000)) for k in result}}
        report.check_result(result,other,prior)
        other['contrasts']['B-A']['lower']=-0.0001
        with self.assertRaises(ValueError):
            report.check_result(result,other,prior)
        with self.assertRaises(ValueError):
            report.panel(y,dict(z,X=y),32)


if __name__ == '__main__':
    unittest.main()
