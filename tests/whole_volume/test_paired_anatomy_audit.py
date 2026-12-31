"""Cross-implementation tests with artificial volumes and missing pairs."""
from copy import deepcopy
from unittest import TestCase
import numpy as np
from cortex import geometry as g
from cortex.study import paired_anatomy_audit as a
from cortex.study import paired_comparison as c
from cortex.study import paired_regions as r
from cortex.study import paired_masks as m


def objects():
    labels = np.zeros((24, 32, 39), dtype='u1')
    labels[7:14, 8:16, 8:13] = 17
    labels[8:16, 11:15, 25:29] = 53
    mm = g.axis_matrix([1., 2., 3.], 1.)
    ref = labels.repeat(2, 1).repeat(2, 2)
    ref[9, 19, 16] = 0
    gm = g.axis_matrix([1., 1.75, 2.75], [1., .5, .5])
    saved = {s: ((np.argwhere(labels == k), mm, labels.shape),
                 (np.argwhere(ref == k), gm, ref.shape)) for s, k in zip('LR', (17, 53), strict=True)}
    return r.estimated(labels, mm), r.estimated(ref, gm), saved


def record(delta):
    x, y, _ = objects()
    t = np.eye(4)
    t[2, 3] = delta
    return dict(result=r.experiment(x, y, t), cycle=dict(maximum=.1, flagged=False),
                qc=True, estimate=True, forward=True, reverse=True, problem=None)


class TestAnatomyAudit(TestCase):
    def test_different_implementations(self):
        x, y, saved = objects()
        for angle in [0., .18, -.13]:
            m = np.eye(4)
            d, e = np.cos(angle), np.sin(angle)
            m[:2, :2] = [[d, e], [-e, d]]
            obs = r.experiment(x, y, m)
            self.assertEqual(a.audit_one(saved, m, obs), 24)
            obs['inverse']['counts']['L']['source'] += 1
            with self.assertRaises(ValueError):
                a.audit_one(saved, m, obs)

    def test_translation_clip(self):
        x, y, saved = objects()
        mat = np.eye(4)
        mat[2, 3] = -8.
        obs = r.experiment(x, y, mat)
        self.assertIsNone(obs['R-2'])
        self.assertLess(a.audit_one(saved, mat, obs), 24)

    def test_recompute_intervals(self):
        examples = [record(t) for t in (0., .4, 1., 2., 3.)]
        values = {k: examples[(i*i+2*i+1) % 5] for i, k in enumerate(m.SCHEDULE)}
        values[3, '7t'] = dict(problem='ineligible', qc=None, estimate=False, reverse=False,
                                forward=False, cycle=dict(maximum=None, flagged=True))
        results = c.aggregate(values)['results']
        self.assertEqual(a.verify_statistics(values, results), 63)
        bad = deepcopy(results)
        bad['3t']['extra'] = bad['3t'].pop('passing_qc')
        with self.assertRaises(ValueError):
            a.verify_statistics(values, bad)
        bad = deepcopy(results)
        bad[c.DIFFERENCE]['signed_volume']['interval'][0] += .001
        with self.assertRaises(ValueError):
            a.verify_statistics(values, bad)
        bad = deepcopy(results)
        bad['7t']['dice']['bounds'][0] = 0.
        with self.assertRaises(ValueError):
            a.verify_statistics(values, bad)
        bad = deepcopy(results)
        bad[c.DIFFERENCE]['dice']['n'] += 1
        with self.assertRaises(ValueError):
            a.verify_statistics(values, bad)
