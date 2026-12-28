import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from cortex.geometry import (apply, display_grid, make_grid, Projector, qc,
                             prepare, reslice, bounds, axis_matrix)


def phantom():
    shape = (136,154,144)
    z,y,x = np.ogrid[tuple(slice(-s//2, s//2) for s in shape)]
    radius = (z / 62)**2 + (y / 71)**2 + (x / 64)**2
    labels = np.zeros(shape, 'u1')
    labels[radius < 1] = 3
    labels[radius < .65] = 2
    labels[radius < .09] = 4
    labels[47:55,49:59,44:100] = 17
    labels[...,72:] = np.take(np.array([0,0,41,42,43]+[0]*12+[53]),labels[...,72:])
    lut = np.zeros(61,'f')
    lut[[2,41]], lut[[3,42]], lut[[4,43]], lut[[17,53]] = 100,75,25,70
    return lut[labels], labels


class TestSupport(unittest.TestCase):
    def test_every_plane_and_orientation(self):
        for angles in [(0,0,0), (7,-16,3), (0,90,0), (180,0,90)]:
            affine = np.eye(4)
            affine[:3,:3] = Rotation.from_euler('xyz', angles, degrees=True).as_matrix() @ np.diag([.8,1.2,1.6])
            mask = np.ones((37,17,13), dtype=bool)
            grid = make_grid(mask, affine)
            p = Projector(mask.shape, affine, grid)
            self.assertEqual(p.support(mask)['covered'],len(mask))
            for i in range(len(mask)):
                slab = np.zeros_like(mask, dtype='f')
                slab[i] = 1
                reduced = p.push(slab)
                self.assertGreater(reduced.max(), 0)
                self.assertAlmostEqual(reduced.sum(dtype='d') / (slab.sum()*p.ratio), 1, places=5)
                restored = p.back(reduced)
                self.assertGreater(restored[i].max(), 0)

    def test_every_actual_depth(self):
        for n in (160,176,189,256):
            shape = (n, 4, 5)
            p = Projector(shape, np.eye(4), make_grid(np.ones(shape,bool), np.eye(4)))
            for i in range(n):
                slab = np.zeros(shape, np.float32)
                slab[i, 1, 3] = 1
                reduced = p.push(slab)
                self.assertGreater(reduced.max(), 0)
                self.assertAlmostEqual(float(reduced.sum()) / p.ratio, 1, places=5)

    def test_reordered_native_frame(self):
        im = np.zeros((17,23,29),'f')
        im[11,2,5] = 1
        matrix = np.array([[0,1,0,19],[0,0,-1,7],[-1,0,0,27],[0,0,0,1]],float)
        display, frame = display_grid(im,matrix)
        self.assertEqual(display.shape, (23,29,17))
        self.assertTrue(np.allclose(apply(frame,np.argwhere(display)[0]), apply(matrix,[11,2,5])))
        self.assertTrue(np.array_equal(reslice(display,frame,matrix,im.shape,0), im))

    def test_oblique_asymmetric_landmark(self):
        data = np.zeros((95,125,117),'f')
        data[62,35,82] = 1
        m = np.eye(4)
        m[:3,:3] = Rotation.from_euler('xyz', [8,21,-9], degrees=True).as_matrix()
        m[:3,3] = [-121,33,10]
        grid = make_grid(np.ones_like(data,bool), m)
        push = Projector(data.shape, m, grid)
        back = push.back(push.push(data))
        self.assertLess(np.linalg.norm(np.unravel_index(back.argmax(), data.shape)-np.array([62,35,82])),4)

    def test_truncation_and_corruption_fail(self):
        shape = (12,13,15)
        p = Projector(shape, np.eye(4), axis_matrix((100,50,0),1.))
        with self.assertRaisesRegex(ValueError,'crop'):
            p.support(np.ones(shape,bool))
        brain, labels = phantom()
        brain[57] = 0
        with self.assertRaisesRegex(ValueError,'blank'):
            qc(brain, labels, np.eye(4))
        with self.assertRaises(ValueError):
            qc(brain, labels, np.diag([3.,1.,1.,1.]))

    def test_from_phantom(self):
        x, l = phantom()
        pack = prepare(x,l,study=True)
        self.assertEqual(pack.features.shape,(10,64,64,64))
        self.assertEqual(len(pack.native), len(x))
        self.assertEqual(pack.coverage['brain'], np.any(l,axis=(1,2)).sum())
        self.assertEqual(pack.coverage['acquired'], pack.coverage['covered']+pack.coverage['background'])
        self.assertTrue(np.allclose(pack.regions,
            pack.features[2:].sum((1,2,3)) / pack.features[1].sum(), atol=1e-6))
        self.assertTrue(np.isfinite(pack.features).all())


if __name__ == '__main__':
    unittest.main()
