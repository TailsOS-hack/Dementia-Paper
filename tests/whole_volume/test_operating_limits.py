"""Synthetic score examples only. No person-level fixtures or MRI files."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from math import ceil
import unittest

import numpy as np
from scipy.special import expit

from cortex.study import operating_limits as limits, operating_report as audit


class OrderTests(unittest.TestCase):
    def test_discrete_counts(self):
        self.assertEqual([limits.precise_count(n) for n in (1, 11, 16, 17, 21, 22, 45, 75, 107)],
                         [2, 12, 17, 17, 21, 22, 42, 67, 94])
        for n in range(1, 60):
            with self.subTest(n=n):
                candidates = [k for k in range(ceil(Fraction(17*n, 20)), n+1)
                              if limits.statistics.exact(k, n)[0] >= .8]
                self.assertEqual(limits.precise_count(n), min(candidates, default=n+1))
        for n in (-1, 0, 1001, 10.01, False):
            with self.assertRaises(ValueError):
                limits.precise_count(n)

    def test_exact_coverage_and_lower_limit(self):
        y = [0]*20+[1]*20
        scores = [0.]*17+[np.nan]*3+[1.]*17+[np.nan]*3
        t = limits.analyze([(y, scores)], 1.)
        self.assertEqual((t['target'], t['target_with_lower_bound']), ('attainable', 'coverage'))
        self.assertEqual((t['common_limit'], t['locked']), (.85, .85))
        self.assertEqual(t['missing_loss'], .15)
        self.assertEqual(t['operating_loss'], 0.)
        t = limits.analyze([(y, [0]*20+[1]*20)], 0.)
        self.assertEqual(t['target_with_lower_bound'], 'attainable')
        self.assertEqual(t['operating_loss'], 1.)

    def test_tied_scores_do_not_split_at_threshold(self):
        y = [0, 0, 1, 1]
        tie = [1., 0., 1., 2.]
        t = limits.analyze([(y, tie)], 1.)
        self.assertEqual(t['target'], 'ordering')
        self.assertEqual(t['common_limit'], .5)
        self.assertEqual(t['locked'], .5)
        self.assertEqual(t['ranking_loss'], .5)
        tie[0] = float(np.nextafter(1., 0.))
        self.assertEqual(limits.analyze([(y, tie)], 1.)['locked'], 1.)

    def test_cross_center_incompatibility(self):
        y = [0]*30+[1]*30
        first = (y, [.1]*30+[.3]*30)
        second = (y, [.3]*30+[.5]*30)
        together = limits.analyze([first, second], .3)
        self.assertEqual(together['target_with_lower_bound'], 'shared_scale')
        self.assertEqual(together['target'], 'shared_scale')
        self.assertEqual(together['common_limit'], 0.)
        self.assertEqual(together['shared_loss'], 1.)
        self.assertEqual(together['separate_limit'], 1.)
        other = (y, [float(np.nextafter(.3, 0.))]*30+[.5]*30)
        fitted = limits.analyze([first, other], .3)
        self.assertEqual(fitted['locked'], 1.)
        self.assertEqual(fitted['target_with_lower_bound'], 'attainable')

    def test_no_calls(self):
        t = limits.analyze([([0, 1], [np.nan]*2)])
        self.assertIsNone(t['locked'])
        self.assertIsNone(t['operating_loss'])
        self.assertEqual(t['target'], 'coverage')
        self.assertEqual(t['target_with_lower_bound'], 'sample_size')
        self.assertEqual(t['common_limit'], 0.)
        self.assertEqual(t['missing_loss'], 1.)
        t = limits.analyze([([0, 1], [0, 0])])
        self.assertEqual(t['ranking_loss'], 1.)
        self.assertIsNone(t['locked'])

    def test_all_small_graphs(self):
        y = [0, 0, 1, 1]
        for v in product((0., 1., 2., np.nan), repeat=4):
            degrees = [min(sum(x < t for x in v[:2]), sum(x >= t for x in v[2:]))
                       for t in (-1., .5, 1.5, 3.)]
            counts = limits.analyze([(y, v)], .5)
            self.assertEqual(counts['common_limit'], max(degrees)/2.)
            self.assertEqual(counts['locked'], degrees[1]/2.)
            self.assertAlmostEqual(sum(counts[k] for k in counts if k.endswith('_loss')),
                                   1.-counts['locked'])

    def test_exact_search_random_tables(self):
        rng = np.random.default_rng(1491)
        for _ in range(50):
            parts = []
            for _ in range(2):
                a, b = rng.integers(1, 25, size=2)
                y = np.r_[np.ones(a), np.zeros(b)]
                z = rng.integers(-3, 5, size=a+b).astype('d')
                z[z == 4] = np.nan
                parts.append((y, z))
            limit = limits.analyze(parts, -1.)
            def brute(t):
                return min(np.mean((s[y == 0] < t) if c == 0 else (s[y == 1] >= t))
                           for y, s in parts for c in (0, 1))
            self.assertEqual(limit['common_limit'], max(map(brute, range(-4, 5))))
            self.assertEqual(limit['locked'], brute(-1))
            transformed = [(y, np.exp(z)) for y, z in parts]
            self.assertEqual(limits.analyze(transformed, float(np.exp(-1.))), limit)
            self.assertEqual(limits.analyze(parts[::-1], -1.), limit)

    def test_order_changes_from_numeric_coding(self):
        row = limits.coarsening([([0., 0., 1., 2.], [.8, .6, .7, .8]), ([3.], [np.nan])])
        self.assertEqual(row, dict(common=4, pairs=6, collapsed=1, reversed=1, split_ties=1))
        for raw, p in [([np.nan], [.1]), ([0], [1.001]), ([-np.inf], [.4]), ([0], [np.inf])]:
            with self.assertRaises(ValueError):
                limits.coarsening([(raw, p)])

    def test_reject_scope_errors(self):
        for table in [([], []), ([1], [0]), ([0, 2], [0., 1.]), ([0, 1], [.1, -np.inf]),
                      ([1, 0], [1]), ([0, 1], [[1., 2.]]), ([0, 1], ['1', '2']),
                      ([0, 1], [2**53, 2**53+1])]:
            with self.assertRaises(ValueError):
                limits.analyze([table])
        for group, cutoff in [([], 0.), ([([0, 1], [0, 1])]*3, 0.),
                              ([([0, 1], [0, 1])], np.nan)]:
            with self.assertRaises(ValueError):
                limits.analyze(group, cutoff)


def fixture():
    rng = np.random.default_rng(817)
    families = dict(L1={}, L3={}, T2={})
    offset = 0
    for center, (ad, cn) in audit.COUNTS.items():
        y = np.r_[np.ones(ad, dtype=int), np.zeros(cn, dtype=int)]
        people = dict(ids=list(range(offset, offset+len(y))), y=y,
                      age=rng.integers(54, 80, size=len(y)))
        offset += len(y)
        names = list(audit.seal.ALL_KINDS)
        if center != 'Besga':
            names.append('P1')
        def make(k):
            z = rng.standard_normal(len(y))+.57*y
            if k != 'T_all':
                z[0] = np.nan
            p = expit(z*.9)
            if k == 'Stable':
                p[:] = np.nan
            return dict(raw=z, p=p, threshold=None if k in ('M', 'Stable') else .5, balanced=None)
        prior = {arm: make(arm) for arm in names}
        families['L1'][center] = dict(people, models=prior)
        for name in ('T2', 'L3'):
            family = {k: prior[k] for k in ('V', 'E', 'J', 'R')}
            family.update({k: make(k) for k in audit.FAMILIES[name]})
            families[name][center] = dict(people, models=family)
    documents = {
        'L1': dict(results=audit.stats.compare(families['L1'], audit.CENTERS, 8)),
        'T2': dict(results=audit.transfer.compare(families['T2'], 8)),
        'L3': dict(results=audit.local.compare(families['L3'], 8))
    }
    return families, documents


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.projects, cls.documents = fixture()

    def test_three_summaries(self):
        out = audit.summarize(self.projects, self.documents)
        saved = json.dumps(out, allow_nan=False)
        self.assertEqual(out['deployed']['calibrated']['centers'], 2)
        self.assertEqual(sum(len(s) for d in out['separate'].values() for s in d.values()), 62)
        for s in ('threshold', 'individual', 'probabilities', 'cutoff', 'subject', 'scores', 'ids'):
            self.assertNotIn(s, saved)
        self.assertIsNone(out['separate']['T2']['COB']['Stable']['calibrated']['locked'])
        self.assertEqual(out['separate']['T2']['COB']['Stable']['calibrated']['missing_loss'], 1.)
        self.assertIsNone(out['separate']['L1']['Besga']['M']['calibrated']['locked'])

    def test_reject_unrelated_scales(self):
        first = self.projects['L1']
        for k, sites in [('A', ('COB', 'CLB')), ('P1', ('COB', 'Besga')), ('P1', ('COB',))]:
            with self.assertRaises(ValueError):
                audit.one({g: first[g] for g in sites}, k, shared=True)
        t = deepcopy(first)
        t['COB']['models']['P1']['threshold'] = .55
        with self.assertRaises(ValueError):
            audit.one({g: t[g] for g in ('COB', 'CLB')}, 'P1', shared=True)

    def test_exclude_repeated_or_unmatched_ids(self):
        a = deepcopy(self.projects)
        a['L1']['CLB']['ids'][0] = a['L1']['COB']['ids'][0]
        with self.assertRaises(ValueError):
            audit.summarize(a, self.documents)
        b = deepcopy(self.projects)
        b['T2']['CLB']['ids'] = b['T2']['CLB']['ids'][::-1]
        with self.assertRaises(ValueError):
            audit.summarize(b, self.documents)

    def test_no_reference_training_and_no_changed_calls(self):
        f, d = deepcopy((self.projects, self.documents))
        f['L1']['Besga']['models']['P1'] = f['L1']['Besga']['models']['A']
        with self.assertRaises(ValueError):
            audit.summarize(f, d)
        f, d = deepcopy((self.projects, self.documents))
        d['L1']['results']['Besga']['detail']['A']['threshold']['tn'] += 1
        with self.assertRaises(ValueError):
            audit.summarize(f, d)
        f, d = deepcopy((self.projects, self.documents))
        f['L1']['COB']['models']['B']['raw'][1:] *= -1.
        with self.assertRaises(ValueError):
            audit.summarize(f, d)


if __name__ == '__main__':
    unittest.main()
