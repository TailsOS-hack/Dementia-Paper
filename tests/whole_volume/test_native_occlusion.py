"""Independent tests of raw source-space interventions and paired estimates."""
import unittest
from types import SimpleNamespace
import numpy as np
from cortex import geometry
from cortex.study import native_occlusion as no


class Occlusion(unittest.TestCase):
    def test_normalized_blur_and_edit_footprint(self):
        x = np.zeros((32,32,32),'f')
        x[8:24,8:24,8:24] = 8.
        fg = x>0
        for s in no.SIGMAS:
            blurred = no.foreground_blur(x,fg,s)
            np.testing.assert_allclose(blurred[fg],8.,atol=.0001)
        x[10,12,15] *= 8
        roi = np.zeros_like(fg)
        roi[8:15,8:15,9:21] = True
        alt,stats = no.implant(x,no.foreground_blur(x,fg,3.),roi,fg)
        self.assertLess(alt[10,12,15],x[10,12,15])
        np.testing.assert_array_equal(alt[~roi],x[~roi])
        self.assertLess(stats['effective_fraction'],stats['native_fraction'])
        with self.assertRaises(ValueError):
            no.implant(x,alt,~roi,fg)
        with self.assertRaises(ValueError):
            no.foreground_blur(x,fg,2)

    def test_project_native_hard_support(self):
        fg = np.ones((25,28,31),bool)
        fg[10,13,16] = False
        g = geometry.axis_matrix([1.,1.,1.],3.)
        mask = np.zeros((9,9,9),bool)
        mask[3,4,5] = True
        proj = no.transfer(mask,g,fg)
        ref = np.zeros_like(fg)
        ref[9:12,12:15,15:18] = True
        np.testing.assert_array_equal(proj,ref&fg)

    def test_fixed_features_and_components(self):
        grid = geometry.Projector((8,8,8),np.eye(4),np.eye(4),(8,8,8))
        x = np.ones((10,8,8,8),'f')
        x[0] = 0.
        src = SimpleNamespace(projector=grid,features=x,metrics={'white':7.,'fluid':2.})
        m = np.ones(x.shape[1:],bool)
        m[:3] = False
        raw = 7*np.ones(m.shape,'f')
        raw[:,5] += 15
        new = no.fixed_labels(src,raw,m)
        self.assertEqual(float(x[0].max()),0.)
        self.assertEqual(float(new[0,3,5,1]),1.5)
        self.assertEqual(float(new[0,3,4,1]),1.)
        np.testing.assert_array_equal(new[0,~m],0)
        np.testing.assert_array_equal(new[1:],x[1:])

    def test_controls_deterministic_missing_map_and_disjoint(self):
        x = np.zeros((10,16,16,16),'f')
        x[1:3] = 1.
        cam = np.arange(16**3).reshape((16,16,16))
        self.assertIsNone(no.matches(x,-cam,1))
        a,b = [no.matches(x,cam,7) for _ in range(2)]
        for key in no.CONDITIONS[1:]:
            np.testing.assert_array_equal(a[key][0],b[key][0])
            self.assertFalse((a[key][0]&a['top'][0]).any())
            self.assertEqual(a[key][0].sum(),a['top'][0].sum())
            self.assertEqual(a[key][1]['tissue_mismatch'],0.)

    def test_outside_edits_and_volume(self):
        z = np.ones((10,10,10),'u1')
        m = np.zeros(z.shape,bool)
        m[0] = True
        new = z.copy()
        new[:2] = 0
        stats = no.changes(z,new,m)
        self.assertAlmostEqual(stats['volume_change_ml'],-.2)
        self.assertEqual(stats['label_change_inside'],1.)
        self.assertEqual(stats['outside_share'],.5)
        self.assertAlmostEqual(stats['label_change_outside'],1/9)
        self.assertIsNone(no.changes(z,z,m)['outside_share'])

    def test_partial_pairs_correct_direction(self):
        def row(full,fixed):
            entry = dict(fixed=dict(drop=fixed,absolute=abs(fixed)))
            if full is None:
                entry['error'] = 'failed'
            else:
                entry['full'] = dict(drop=full,absolute=abs(full))
            return entry
        r = no.summary([dict(top=row(.1,.04),random=row(-.1,.02),low=row(.05,.01)),
                        dict(top=row(None,.04),random=row(.1,.01),low=row(None,.01)),{}])
        self.assertEqual(r['missing_maps'],1)
        v = r['top_minus_random']
        self.assertAlmostEqual(v['full_drop']['mean'],.2)
        self.assertAlmostEqual(v['full_minus_fixed_drop']['mean'],.18)
        self.assertEqual(v['full_drop']['missing'],2)
        self.assertEqual(v['full_absolute']['mean'],0.)
        self.assertEqual(v['fixed_drop']['n'],2)
        self.assertEqual(r['conditions']['top']['failures'],{'failed':1})
