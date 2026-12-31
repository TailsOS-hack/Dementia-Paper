"""Synthetic anisotropy, coordinate, laterality, clipping and overlap checks."""
from unittest import TestCase
import numpy as np
from cortex import geometry
from cortex.study import paired_regions as p


def masks():
    labels = np.zeros((22, 24, 36), dtype='u1')
    labels[8:12, 9:15, 7:11] = 17
    labels[7:13, 8:14, 22:28] = 53
    return labels


def forward(dx):
    m = np.eye(4)
    m[2, 3] = dx
    return m


class TestOverlap(TestCase):
    def test_discrete_and_shifted(self):
        pair = p.estimated(masks(), np.eye(4))
        t = p.experiment(pair, pair, np.eye(4))
        self.assertEqual(t['main']['measures']['both']['dice'], 1.)
        self.assertEqual(t['main'], t['inverse'])
        self.assertEqual(t['volume']['both']['relative'], 0.)
        self.assertEqual(t['R-2']['counts']['L']['intersection'], 48)
        self.assertEqual(t['R+2']['counts']['R']['intersection'], 144)
        self.assertAlmostEqual(t['R+2']['measures']['both']['dice'], 192 / 312)
        self.assertNotAlmostEqual(t['R+2']['measures']['both']['dice'], (.5 + 2/3)/2)
        self.assertEqual(t['A-2']['counts']['both']['intersection'], 208)

    def test_omit_erc_and_preserve_tail(self):
        a = np.arange(8, dtype='f').reshape(2, 2, 2)
        q = p.manual(a, np.eye(4))
        self.assertEqual(q.count, 6)
        self.assertTrue(q.mask[1, 1, 1])
        self.assertFalse(q.mask[1, 0, 1])
        for v in [-1., 8., .6, np.nan, np.inf]:
            a[0, 0, 0] = v
            with self.subTest(value=v), self.assertRaises(ValueError):
                p.manual(a, np.eye(4))
        with self.assertRaises(ValueError):
            p.manual(np.ones_like(a)*5, np.eye(4))

    def test_missing_reversed_and_overlapping_sides(self):
        base = masks()
        with self.assertRaises(ValueError):
            p.estimated(base[:, :, ::-1], np.eye(4))
        with self.assertRaises(ValueError):
            p.estimated(base * (base != 17), np.eye(4))
        q = p.estimated(base, np.eye(4))
        overlap = base == 17
        overlap[8, 9, 22] = True
        q['L'] = p.crop(overlap, np.eye(4))
        with self.assertRaises(ValueError):
            p.check_pair(q)
        with self.assertRaises(ValueError):
            p.check_pair({'L': q['L']})

    def test_two_grids_same_physical_region(self):
        a = masks()
        b = a.repeat(2, 0).repeat(3, 2).transpose(2, 0, 1)
        frame = geometry.axis_matrix([-.25, 0., -1/3], [.5, 1., 1/3])[:, [2, 0, 1, 3]]
        q = p.estimated(a, np.eye(4))
        r = p.estimated(b, frame)
        t = p.experiment(q, r, np.eye(4))
        self.assertEqual(t['main']['measures']['both']['dice'], 1.)
        self.assertEqual(t['inverse']['measures']['both']['dice'], 1.)
        self.assertEqual(t['main']['counts']['both']['target'], 312*6)
        self.assertEqual(t['inverse']['counts']['both']['target'], 312)
        self.assertAlmostEqual(t['volume']['both']['relative'], 0.)

    def test_out_of_field_is_unavailable(self):
        q = p.estimated(masks(), np.eye(4))
        t = p.experiment(q, q, forward(8))
        self.assertEqual(t['main']['measures']['both']['dice'], 0.)
        self.assertIsNone(t['R+2'])
        self.assertIsNone(t['inverse'])
        with self.assertRaises(p.Incomplete):
            p.evaluate(q, q, forward(8.01))

    def test_rotated_reference(self):
        a = masks()
        other = a[::-1, ::-1, :]
        m = np.diag([-1., -1., 1., 1.])
        m[:2, 3] = np.array(a.shape[:2]) - 1
        score = p.experiment(p.estimated(a, np.eye(4)), p.estimated(other, np.eye(4)), m)
        self.assertEqual(score['main']['measures']['both']['dice'], 1.)
        self.assertEqual(score['main']['counts']['both']['intersection'], 312)

    def test_reject_impossible_counts(self):
        for x, y, n in [(0, 3, 0), (5, 6, -1), (5, 4, 5)]:
            with self.assertRaises(ValueError):
                p.ratios(dict(source=x, target=y, intersection=n))
