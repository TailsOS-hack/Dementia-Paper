"""Synthetic held-out replay and interval audits for the adaptive training experiment."""
from copy import deepcopy
from unittest import TestCase

import numpy as np

from cortex.study import center_lock as control, group_lock, group_report as report, group_audit as audit
from test_center_training import roster, logs


def make():
    rows = roster()
    prior = logs(rows)
    old = dict(calibrations=control.compute(rows, prior))
    raw = []
    for i, predicted in enumerate(prior):
        item = {}
        for key, values in predicted.items():
            item[key] = {}
            if rows[i]['accepted']:
                for name in ('E', 'V'):
                    item[key][name] = list(values[name])
                    item[key]['Adaptive'+name] = [float(np.float32(x+(.2 if i % 3 else -.37)))
                                                  for x in values[name]]
        raw.append(item)
    return rows, raw, prior, old


class Analysis(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = make()
        cls.cuts = group_lock.rules(*cls.inputs)
        cls.cases = report.subsets(*cls.inputs[:2], cls.cuts)
        cls.table = report.summarize(cls.cases, 150)

    def test_independent_analysis(self):
        rows, raw, _, _ = self.inputs
        self.assertEqual(audit.rules(rows, raw, self.cuts), 16)
        n = audit.statistics(rows, raw, self.cuts, self.table, 150)
        self.assertEqual(n, 558)
        audit.criteria(self.table, report.criteria(self.table))

    def test_sealed_training_and_inference(self):
        for k, spec in self.cuts.items():
            for i, m in spec['source']:
                bit = audit.original.BITS[self.inputs[0][i]['origin']['center']]
                self.assertEqual(bit | m, int(k))
                self.assertEqual(bit & m, 0)
        bad = deepcopy(self.cuts)
        bad['3']['source'][0][1] = 3
        with self.assertRaises(ValueError):
            audit.rules(*self.inputs[:2], bad)

    def test_cannot_change_signed_seed_or_order(self):
        for case in range(5):
            rows, raw, prior, old = deepcopy(self.inputs)
            k = next(iter(raw[0]))
            if case == 0:
                raw[0][k]['E'][0] += .01
            if case == 1:
                raw[0][k]['AdaptiveE'].pop()
            if case == 2:
                raw[0][k]['AdaptiveE'][0] = float('nan')
            if case == 3:
                raw[0]['1'] = raw[0].pop(k)
            if case == 4:
                raw[9][k]['E'] = [.1, .1, .1]
            with self.assertRaises(ValueError):
                group_lock.rules(rows, raw, prior, old)

    def test_stratified_draws_agree_exactly(self):
        rng = np.random.default_rng(86)
        stream = np.random.Generator(np.random.PCG64(86))
        for n, m in ((11, 21), (45, 22), (75, 107)):
            y = np.r_[np.zeros(n, int), np.ones(m, int)]
            rows = report.draws(rng, y, 617)
            np.testing.assert_array_equal(rows.T, audit.resample(stream, y, 617))
            np.testing.assert_array_equal(rows[0], np.ones(n+m))
            self.assertTrue((rows[:, y == 0].sum(1) == n).all())
            self.assertTrue((rows[:, y == 1].sum(1) == m).all())

    def test_class_failure_charged_and_minimum_recalculated(self):
        for name in audit.ARMS:
            rates = []
            for group in self.cases.values():
                y = group['y']
                z = group['models'][name]['raw']
                for side in (0, 1):
                    correct = (y == side) & np.isfinite(z) & ((z >= 0) == side)
                    rates.append(int(correct.sum())/int((y == side).sum()))
            self.assertEqual(min(rates), self.table['overall']['models'][name]['minimum']['estimate'])
        table = deepcopy(self.table)
        table['overall']['contrasts']['AdaptiveE-E']['minimum']['ci'][0] -= .1
        with self.assertRaises(ValueError):
            audit.statistics(*self.inputs[:2], self.cuts, table, 150)

    def test_side_of_minimum_can_change(self):
        # The smallest paired difference need not equal the difference of minima.
        cases = deepcopy(self.cases)
        for i, c in enumerate(report.GROUPS):
            item = cases[c]
            y = item['y']
            for name, worst in [('E', 0), ('AdaptiveE', 1)]:
                m = item['models'][name]
                allow = np.isfinite(m['raw'])
                v = np.where(y, 1., -1.)
                if i == worst:
                    v[np.flatnonzero(y == 0)[:5]] = 1.
                m['raw'][allow] = v[allow]
                m['p'][allow] = np.where(v[allow] == 1., .75, .25)
        table = report.summarize(cases, 30)
        self.assertEqual(table['overall']['contrasts']['AdaptiveE-E']['minimum']['estimate'], 0)
        self.assertLess(table['COB']['contrasts']['AdaptiveE-E']['zero_rule_specificity']['estimate'], 0)
        self.assertGreater(table['Besga']['contrasts']['AdaptiveE-E']['zero_rule_specificity']['estimate'], 0)

    def test_fails_closed_on_tampered_gate(self):
        gates = report.criteria(self.table)
        gates['ranking'] = not gates['ranking']
        with self.assertRaises(ValueError):
            audit.criteria(self.table, gates)
