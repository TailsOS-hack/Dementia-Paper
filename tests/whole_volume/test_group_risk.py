"""Synthetic tests of training exposure, adaptive cells and intervention isolation."""
from copy import deepcopy
import math
from unittest import TestCase

import numpy as np
import torch

from cortex.study import group_risk as risk, group_train as train, group_history as history
from test_center_training import roster


class Weights(TestCase):
    def setUp(self):
        self.g = np.array(['Besga']*3 + ['CLB']*2)
        self.y = np.array([1, 1, 0, 1, 0])
        self.b = np.array([.5, .9, 1.4, 1.1, 1.1])
        self.a, self.p = risk.layout(self.g, self.y, self.b)

    def test_correct_cell_weights(self):
        np.testing.assert_array_equal(self.a, [1, 1, 0, 3, 2])
        np.testing.assert_allclose(self.p, [.28, .28, .22, .22])
        w, q = risk.weights(self.b, self.a, self.p, np.zeros(4))
        np.testing.assert_array_equal(w, self.b)
        np.testing.assert_allclose(q, self.p)

    def test_common_loss_has_no_effect(self):
        u = np.zeros(4)
        r, v = risk.update(np.zeros(5), self.y, self.b, self.a, self.p, u)
        np.testing.assert_allclose(r, math.log(2))
        np.testing.assert_allclose(v, u, atol=1e-14)
        w, _ = risk.weights(self.b, self.a, self.p, v)
        np.testing.assert_allclose(w, self.b)

    def test_weight_tracks_errors_not_frequency(self):
        u = np.zeros(4)
        r, v = risk.update(np.array([-12., -3., -5., 6., -4.]), self.y, self.b,
                           self.a, self.p, u)
        self.assertAlmostEqual(r[1], (.5*math.log1p(math.exp(12))+.9*math.log1p(math.exp(3)))/1.4)
        w, q = risk.weights(self.b, self.a, self.p, v)
        self.assertGreater(q[1], self.p[1])
        self.assertAlmostEqual(w[0]/w[1], self.b[0]/self.b[1])
        self.assertAlmostEqual(w.sum(), 5.)
        self.assertTrue((w >= .5*self.b).all())
        _, next_u = risk.update(np.zeros(5), self.y, self.b, self.a, self.p, v)
        np.testing.assert_allclose(next_u, .8*v)

    def test_extreme_and_constant_shift(self):
        u = np.array([900., 0., -2000., 25.])
        first, q = risk.weights(self.b, self.a, self.p, u)
        other, _ = risk.weights(self.b, self.a, self.p, u-2345.)
        np.testing.assert_array_equal(first, other)
        self.assertEqual(q[0], 1.)
        self.assertAlmostEqual(first.sum(), self.b.sum())
        for y in [0, 1]:
            self.assertEqual(history.risk(1000., y), (1-y)*1000.)

    def test_duplicate_or_incomplete_or_unknown_inputs(self):
        for g, y, b in [(self.g, self.y, self.b*2), (self.g, np.zeros(5), self.b),
                        (self.g, self.y, np.array([1, 1, 2, 1, 0])),
                        (np.array(['ABC']*5), self.y, self.b),
                        (np.array(['COB','COB','CLB','CLB','CLB']), self.y, self.b)]:
            with self.assertRaises(ValueError):
                risk.layout(g, y, b)
        with self.assertRaises(ValueError):
            risk.update(np.zeros(5), 1-self.y, self.b, self.a, self.p, np.zeros(4))
        with self.assertRaises(ValueError):
            risk.weights(self.b, self.a, self.p[::-1], np.zeros(4))
        with self.assertRaises(ValueError):
            risk.weights(self.b, self.a, self.p, np.full(4, np.nan))

    def test_respects_cell_order_after_permutation(self):
        x = np.array([3, 1, 0, 4, 2])
        a, p = risk.layout(self.g[x], self.y[x], self.b[x])
        np.testing.assert_array_equal(self.a[x], a)
        np.testing.assert_allclose(self.p, p)

    def test_layout_of_every_split(self):
        self.assertEqual(len(train.keys()), 42)
        self.assertEqual(len(set(train.keys())), 42)
        rows = roster()
        for mask, arm, _ in train.keys():
            ids, y, weights = train.base.subset(rows, mask, arm)
            centers = np.array([rows[i]['origin']['center'] for i in ids])
            a, p = risk.layout(centers, y, weights)
            self.assertEqual(len(p), mask.bit_count()*2)
            self.assertTrue(all(train.sampling.group_key(c) & mask for c in centers))
            self.assertTrue(all(rows[i]['accepted'] for i in ids))
            u = np.zeros_like(p)
            for j in range(36):
                w, _ = risk.weights(weights, a, p, u)
                self.assertAlmostEqual(w.sum(), len(ids))
                self.assertTrue(np.all(w >= .5*weights))
                _, u = risk.update(np.sin(np.arange(len(ids))+j), y, weights, a, p, u)


class Example:
    def __init__(self):
        self.records = roster()
        self.order = []
        self.gen = torch.Generator().manual_seed(9143)
        self.signal = torch.rand((12, 1, 32, 32, 32), generator=self.gen)

    def batch(self, ids, kind, device, generator):
        self.order.extend(ids.tolist())
        n = len(ids)
        x = torch.zeros((n, 10, 32, 32, 32))
        x[:, 1, 4:-4, 4:-4, 4:-4] = 1.
        x[:, :1] = self.signal[ids]*x[:, 1:2]
        x[:, 2:] = torch.tensor([self.records[k]['ratios'] for k in ids])[:, :, None, None, None]*x[:, 1:2]
        return train.nets.augment(x, kind, generator).to(device)


class PairedTraining(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_both_initial_epochs_and_full_history_check(self):
        for kind in ('E', 'V'):
            data = Example()
            _, control = train.base.fit_one(data, 1, kind, 101, 'cpu', epochs=3)
            order = data.order.copy()
            data.order = []
            _, row = train.one(data, 1, kind, 101, 'cpu', epochs=3)
            self.assertEqual(control['history'][0], row['history'][0])
            self.assertEqual(order, data.order)
            self.assertEqual(sorted(order), sorted(control['indices']*3))
            ids, y, b = train.base.subset(data.records, 1, kind)
            centers = ['Besga']*len(ids)
            result = history.trajectory(row, y.tolist(), centers, b.tolist())
            self.assertEqual(result['exposures'], len(order))
            self.assertGreater(result['maximum'], 1.)
            for key in ('order', 'risk', 'q', 'weights', 'logits', 'after', 'effective'):
                altered = deepcopy(row)
                entry = altered['trace'][1]
                if isinstance(entry[key], list):
                    entry[key][0] += .2
                elif isinstance(entry[key], str):
                    entry[key] = 'bad'
                else:
                    entry[key] += .1
                with self.assertRaises(ValueError):
                    history.trajectory(altered, y.tolist(), centers, b.tolist())

    def test_no_effect_of_excluded_records(self):
        a, b = Example(), Example()
        for row in b.records:
            if row['origin']['center'] != 'Besga' or not row['accepted']:
                row['origin']['age'] = 101
                row['origin']['y'] = 1-row['origin']['y']
                row['ratios'] = [10.]*8
        params = (1, 'V', 101, 'cpu', 2)
        m, one = train.one(a, *params)
        n, two = train.one(b, *params)
        self.assertEqual(one['trace'], two['trace'])
        self.assertEqual(one['history'], two['history'])
        self.assertTrue(all(torch.equal(x, n.state_dict()[k]) for k, x in m.state_dict().items()))

    def test_cannot_train_invalid_arm(self):
        with self.assertRaises(ValueError):
            train.one(Example(), 1, 'A', 101, 'cpu')
