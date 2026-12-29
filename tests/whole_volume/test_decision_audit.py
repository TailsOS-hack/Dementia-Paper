import copy
from fractions import Fraction as Q
from itertools import product
import unittest

import numpy as np

from cortex.study import decision_audit as exact
from cortex.study import paired_stats as reference


class TestDecisionAudit(unittest.TestCase):
    def test_stratified_difference_against_literal_expansion(self):
        labels = [0, 1, 1, 0, 1]
        indices = list(product((0, 3), (0, 3), (1, 2, 4), (1, 2, 4), (1, 2, 4)))
        counts = [np.bincount(index, minlength=5) for index in indices]
        rng = np.random.default_rng(1929)
        for width in [1, 3]:
            for _ in range(10):
                d = rng.integers(-1, 2, (5, width))
                result, interval = exact.exact(labels, d, counts)
                def literal(index):
                    parts = []
                    for k in [0, 1]:
                        rows = [int(d[i, j]) for i in index if labels[i] == k for j in range(width)]
                        parts.append(Q(sum(rows), len(rows)))
                    return sum(parts)/2
                actual = sorted(map(literal, indices))
                # 108 resamples. The first percentile index is 107 / 40.
                expected = (actual[2]*Q(13, 40) + actual[3]*Q(27, 40),
                            actual[-3]*Q(13, 40) + actual[-4]*Q(27, 40))
                self.assertEqual(result, literal(range(5)))
                self.assertEqual(interval, expected)

    def test_unequal_class_counts_exact_cancellation(self):
        y = [0]*11+[1]*21
        d = np.zeros((32, 3), dtype=int)
        d[:3] = [[1, 0, 0], [1, 0, 0], [-1, -1, 0]]
        p, interval = exact.exact(y, d, exact.check.bootstrap(y))
        self.assertEqual(p, 0)
        self.assertLess(interval[0], 0)
        self.assertGreater(interval[1], 0)
        d[3, 0] = -1
        p, _ = exact.exact(y, d, exact.check.bootstrap(y))
        self.assertEqual(p, -Q(1, 66))

    def test_zero_boundary_and_corrupt_counts(self):
        y = [0, 0, 0, 1, 1, 1, 1]
        a = {k:np.full((7, 4), .6) for k in 'EF'}
        a['F'][0, 1] = .1
        a['F'][1, 2] = .1
        a['F'][2, 1:3] = .1
        a['E'][0, 1:] = .1
        a['E'][1, 2] = .1
        for k in 'EF':
            a[k][5, 1] = np.nan
        cuts = {k:[.55]*len(y) for k in 'EF'}
        s = reference.stressed(y, a, cuts, exact.LEVELS)
        people = [{v:({k:float(a[k][i,j]) for k in 'EF'} if (i, j) != (5, 1) else
                      dict(failure='synthetic')) for j, v in enumerate(exact.LEVELS)}
                  for i in range(len(y))]
        rows = dict(people=people, thresholds=cuts)
        small = copy.deepcopy(s)
        small['difference']['stressed_balanced']['mean'] = -5e-18
        out = exact.compare(rows, y, small)
        point, _, signs = out['F_E', 'stressed_balanced']
        self.assertEqual(point, 0)
        self.assertIn('point', signs)
        for action in ['mean', 'hits', 'interval', 'failure']:
            changed, cases = copy.deepcopy(s), copy.deepcopy(rows)
            if action == 'mean':
                changed['difference']['stressed_balanced']['mean'] = -.1
            if action == 'hits':
                changed['arms']['E']['views']['clean']['tp'] -= 1
            if action == 'interval':
                changed['difference']['clean_balanced']['ci'][0] -= .1
            if action == 'failure':
                cases['people'][5]['field'].pop('failure')
            with self.assertRaises(ValueError):
                exact.compare(cases, y, changed)

    def test_reject_non_integer_unbalanced_and_malformed_inputs(self):
        y = [0, 1]
        for labels, vectors, counts in [
            (y, [[.0], [1.]], [[1,1], [1,1]]),
            (y, [[2], [1]], [[1,1], [1,1]]),
            (y, [[0, 0], [1,0]], [[1,1], [1,1]]),
            (y, [[0], [0]], [[1,1], [0,2]]),
            (y, [[0], [0]], [[1,1], [-1,3]]),
            ([0,0], [[0], [1]], [[1,1], [1,1]])]:
            with self.assertRaises(ValueError):
                exact.exact(labels, vectors, counts)
