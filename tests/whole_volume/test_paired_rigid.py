"""Synthetic correspondence, failure reporting and matrix checks for WHV-V3."""
import unittest
from unittest.mock import patch
import numpy as np
import SimpleITK as sitk
from cortex import geometry as g
from cortex.study import paired_rigid as r


def phantom(n):
    z, y, x = np.mgrid[:n, :n, :n] / n
    outer = ((z-.46)/.42)**2 + ((y-.54)/.39)**2 + ((x-.49)/.35)**2
    values = 6 + (3*x - 2*y + z) + 1.6*np.cos(17*y + 4*x)*np.sin(20*x - 3*z) + np.sin(15*z+y)
    values[((z-.57)/.15)**2 + ((y-.41)/.07)**2 + ((x-.56)/.11)**2 < 1] += 6
    return np.where(outer < 1, values, 0).astype('f')


class PairedRigid(unittest.TestCase):
    def test_inverse_contrast_and_known_rotation(self):
        src = phantom(72)
        m = g.axis_matrix((-37, -27, -33), 1.)
        tx = sitk.Euler3DTransform()
        tx.SetRotation(.04, -.08, .067)
        tx.SetTranslation((2., -3., 1.))
        expected = r.transform_matrix(tx)
        first = r.image(src, m)
        second = r.image(np.where(src > 0, 21. - src, 0), expected @ m)
        old = sitk.ProcessObject_GetGlobalDefaultNumberOfThreads()
        try:
            sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
            v = r.pair(first, second, np.zeros(3), 11037)
        finally:
            sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(old)
        points = g.apply(m, g.bounds(src.shape))
        actual = np.asarray(v['forward']['matrix'])
        dist = np.linalg.norm(g.apply(actual, points) - g.apply(expected, points), axis=1)
        self.assertLess(float(dist.max()), 1.)
        self.assertLess(v['cycle']['maximum'], 1.)
        self.assertFalse(v['cycle']['flagged'])
        self.assertEqual(v['reverse']['seed'], 11038)

    def test_rotation_center(self):
        tx = sitk.Euler3DTransform()
        tx.SetCenter((1., 2., 3.))
        tx.SetRotation(0., 0., np.pi/2)
        tx.SetTranslation((4., 5., 6.))
        m = r.transform_matrix(tx)
        self.assertTrue(np.allclose(g.apply(m, (3., -2., -2.)), [9., -8., -5.]))
        self.assertAlmostEqual(np.linalg.det(m[:3, :3]), 1.)
        for value in (-1., 1.02, .5, np.nan):
            with self.subTest(scale=value), self.assertRaises(ValueError):
                r.rigid(np.diag([1., 1., value, 1.]))

    def test_block_means_keep_centers_and_orientation(self):
        a = np.arange(33*27*19, dtype=np.float32).reshape(33, 27, 19)
        m = g.axis_matrix([39., 2., -8.], [.35, .5, 1.25])
        m[1, 1] *= -1
        m[[0, 2]] = m[[2, 0]]
        b, grid = r.reduce(a, m)
        self.assertEqual(b.shape, (11, 13, 19))
        for i in [(0, 1, 3), (4, 9, 15), (10, 12, 18)]:
            x, y, z = i
            self.assertAlmostEqual(b[i], a[3*x:3*x+3, 2*y:2*y+2, z].mean())
            self.assertTrue(np.allclose(g.apply(grid, i), g.apply(m, [3*x + 1, 2*y + .5, z])))
        r.image(a, m)
        for blank in (np.zeros(a.shape), np.full(a.shape, np.nan)):
            with self.assertRaises(ValueError):
                r.image(blank, m)

    def test_roundtrip_reports_rotations_and_translation_threshold(self):
        a = np.eye(4)
        m = np.eye(4)
        m[:2, :2] = [[0., 1.], [-1., 0.]]
        self.assertTrue(r.cycle(a, m, np.zeros(3))['flagged'])
        self.assertFalse(r.cycle(m, m.T, np.zeros(3))['flagged'])
        a[0, 3] = 3.
        self.assertFalse(r.cycle(a, np.eye(4), np.zeros(3))['flagged'])
        a[0, 3] += .001
        self.assertTrue(r.cycle(a, np.eye(4), np.zeros(3))['flagged'])

    def test_missing_direction_is_retained(self):
        valid = dict(matrix=np.eye(4).tolist())
        for i in range(2):
            seq = [valid, valid]
            seq[i] = RuntimeError('synthetic fit failure')
            with patch.object(r, 'align', side_effect=seq):
                v = r.pair(None, None, np.zeros(3), 45)
            self.assertTrue(v['cycle']['flagged'])
            self.assertIsNone(v['cycle']['maximum'])
            self.assertIsNone(v[['forward', 'reverse'][i]])
            self.assertEqual(v[['reverse', 'forward'][i]], valid)
