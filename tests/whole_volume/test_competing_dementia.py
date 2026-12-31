"""Synthetic challenge with deliberate score ties, rejection and incomplete demographics."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from cortex.study import (competing_check as audit, competing_prepare as prep,
                          competing_score as score, competing_statistics as stats)


def roster():
    rows = []
    for c, values in [('COB', [.8, .1, None, .5]), ('CLB', [None, .1])]:
        for kind, p in [('AD', .9), ('CN', .1), *(('FTD', v) for v in values)]:
            rows.append(dict(key=str(len(rows)), group=kind, center=c, age=64., sex='F',
                             p=p, accepted=p is not None, call=None if p is None else p >= .5))
    return rows


def summarize(rows):
    expected = {(c, g): 1 for c in stats.CENTERS for g in stats.OTHER}
    expected.update({('COB', 'FTD'): 4, ('CLB', 'FTD'): 2})
    return stats.summarize(rows, .5, expected)


class IndependentCalculations(TestCase):
    def test_equal_center_not_equal_participant(self):
        rows = roster()
        result = summarize(rows)
        self.assertEqual(result['pooled']['all'], 1/3)
        self.assertEqual(result['pooled']['scored'], .5)
        self.assertEqual(result['pooled']['missing'], 2)
        self.assertEqual(result['equal'], dict(all=.25, scored=1/3, unavailable=.375,
                                               bounds=[.25, .625]))
        self.assertEqual(summarize(rows[::-1]), result)
        audit.confirm_results(rows, .5, result)

    def test_empty_scored_center_preserved(self):
        rows = roster()
        rows[-1].update(call=None, p=None, accepted=False)
        result = summarize(rows)
        self.assertIsNone(result['equal']['scored'])
        self.assertEqual(result['equal']['bounds'], [.25, .875])
        empty = result['centers']['CLB']['ordering']['AD']['all']
        self.assertEqual(empty['pairs'], 0)
        self.assertIsNone(empty['fraction'])
        audit.confirm_results(rows, .5, result)

    def test_exact_degenerate_values(self):
        for value in (0., 1.):
            rows = roster()
            for r in rows:
                r.update(p=value, accepted=True, call=value >= .5)
            result = summarize(rows)
            self.assertEqual(result['distribution']['exact'], [value]*2)
            self.assertEqual(result['distribution']['bootstrap'], [value]*2)
            audit.confirm_results(rows, .5, result)

    def test_matches_and_half_ties(self):
        left = [dict(key='1', p=.5, sex='F', age=73), dict(key='2', p=.9, sex='M', age=None)]
        right = [dict(key=str(3+i), p=p, sex=sex, age=age)
                 for i, (sex, age, p) in enumerate((('F', 70, .5), ('F', 69.99, .1),
                     (None, 72, .4), ('F', 76, .2), ('M', 74, .3), ('F', 71, None)))]
        self.assertEqual(stats.ordering(left, right, True),
                         dict(pairs=2, higher=1, ties=1, fraction=.75, left=1, right=2))
        for matched in (True, False):
            self.assertEqual(stats.ordering(left, right, matched), audit.matches(left, right, matched))
        left[0]['sex'] = None
        self.assertIsNone(stats.ordering(left, right, True)['fraction'])

    def test_exhaustive_tied_and_missing_values(self):
        from itertools import product
        patterns = list(product([None, 0., .5, 1.], repeat=2))
        for a, b in product(patterns, repeat=2):
            left, right = [[dict(key=(j, k), p=p, age=62+k, sex='M') for k, p in enumerate(items)]
                           for j, items in enumerate((a, b))]
            self.assertEqual(stats.ordering(left, right, True), audit.matches(left, right, True))

    def test_realistic_counts_integer_and_float_agree(self):
        cases = [[dict(key=f'q-{j:03}', p=p, call=p >= .5)
                  for j, p in enumerate([.7]*k+[.2]*(n-k))]
                 for n, k in [(80, 21), (35, 25)]]
        expected = audit.distribution(cases, .5)
        calculated = stats.intervals(cases)
        for k in expected:
            np.testing.assert_allclose(calculated[k], expected[k], rtol=0, atol=1e-12)
        self.assertLess(calculated['max_cdf_gap'], .025)

    def test_incorrect_decision_or_population(self):
        for i, delta in [(0, {'group': 'FTD'}), (0, {'p': np.nan}), (0, {'call': False}),
                         (1, {'key': '0'}), (1, {'sex': 'unknown'}), (2, {'accepted': False}),
                         (3, {'p': -1.}), (4, {'call': False}), (5, {'call': False})]:
            rows = roster()
            rows[i].update(**delta)
            with self.assertRaises(ValueError):
                summarize(rows)
        with self.assertRaises(ValueError):
            summarize(roster()[:-1])

    def test_corruption_of_results(self):
        rows = roster()
        result = summarize(rows)
        for key in ('exact', 'bootstrap', 'estimate'):
            wrong = deepcopy(result)
            wrong['distribution'][key] = -1
            with self.assertRaises(ValueError):
                audit.confirm_results(rows, .5, wrong)
        result['centers']['COB']['ordering']['AD']['matched']['pairs'] += 1
        with self.assertRaises(ValueError):
            audit.confirm_results(rows, .5, result)

    def test_exact_weights(self):
        self.assertEqual(audit.exact_weights(3, 1), [8, 12, 6, 1])
        self.assertEqual(audit.exact_weights(3, 3), [0, 0, 0, 27])
        self.assertEqual(audit.exact_weights(3, 0), [27, 0, 0, 0])


class Preparation(TestCase):
    def test_intake_failure_skips_volume(self):
        with patch.object(prep.scan, 'analyze') as f:
            x, row = prep.prepare_one(Path('.'), dict(issues=['duplicate']))
            self.assertIsNone(x)
            self.assertEqual(row, dict(accepted=False, stage='intake', failure='duplicate'))
            f.assert_not_called()

    def test_earlier_overlap_stops_before_input(self):
        links = [(dict(index=0), dict(previous=True))]
        with patch.object(prep.group, 'validate', return_value=links), \
                patch.object(prep.quarantine, 'verified', return_value=[set()]*3):
            with self.assertRaisesRegex(ValueError, 'earlier image'):
                prep.inputs(Path('.'))

    def test_rejected_receipt_never_has_a_tensor(self):
        origin = dict(center='COB', issues=['duplicate'], index=0)
        with TemporaryDirectory() as d:
            out = Path(d)
            record = dict(accepted=False, stage='intake', failure='duplicate')
            prep.cache_one(out, 0, origin, None, record)
            self.assertTrue((out/'000.json').is_file())
            self.assertFalse((out/'000.npy').exists())
            with self.assertRaises(ValueError):
                prep.cache_one(out, 1, origin, None, record)
            with self.assertRaises(ValueError):
                prep.cache_one(out, 0, origin, np.zeros(1), record)
            with self.assertRaises(ValueError):
                prep.tensor(out, record)

    def test_cache_seal(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            out = root/prep.OUT
            out.mkdir()
            origin = dict(issues=[], center='CLB', index=0)
            evidence = dict(accepted=True, coverage=dict(brain=10, covered=10, acquired=20),
                            brain_axes=[10, 10, 10], shape=[20]*3, mass_error=0.)
            x = np.zeros((10, 64, 64, 64), dtype=np.float32)
            prep.cache_one(out, 0, origin, x, evidence)
            record = prep.read(out/'000.json')
            np.testing.assert_array_equal(prep.tensor(root, record), x)
            with (out/'000.npy').open('ab') as f:
                f.write(b'changed')
            with self.assertRaises(ValueError):
                prep.tensor(root, record)

    def test_prediction_and_explanation_must_agree(self):
        output = SimpleNamespace(probability=.5, called_ad=True, raw=[0.]*3, error=0.)
        model = SimpleNamespace(threshold=.5, explain=lambda x: output,
                                predict=lambda x: (np.array([.5]), np.zeros((1, 3))))
        self.assertIs(score.predict(model, 0)['call'], True)
        output.called_ad = False
        with self.assertRaises(ValueError):
            score.predict(model, 0)
        output.called_ad = True
        output.probability = .500002
        with self.assertRaises(ValueError):
            score.predict(model, 0)

    def test_independent_network_replay(self):
        def constant(v):
            return lambda x, valid: torch.tensor(v)
        values = [-.25, .75, .25]
        raw, p, gap = audit.independently_score([constant(v) for v in values],
                                                np.zeros(1, np.float32),
                                                dict(slope=2., offset=-.5))
        self.assertEqual((raw, p, gap), (values, .5, 0.))
