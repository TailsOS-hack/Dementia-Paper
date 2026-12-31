"""WHV-V3 alignment checks without any released or real scans."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import nibabel as nib
import numpy as np

from cortex import geometry
from cortex.study import paired_alignment as pipeline
from cortex.study import paired_masks as frames
from cortex.study.prepare import digest


def fixture():
    a = np.arange(36*32*30, dtype=np.float32).reshape(36, 32, 30)
    target = dict(shape=list(a.shape), frame=np.eye(4).tolist(), gap=0.)
    display = dict(shape=list(a.shape), frame=np.eye(4).tolist(), center=[17.5, 15.5, 14.5])
    fit = dict(matrix=np.eye(4).tolist(), points=2000, metric=-.5, final_step=5)
    return dict(method='example', key='item', forward=dict(fit, seed=100), reverse=dict(fit, seed=101),
                target=target, display=display, cycle=dict(center=0., maximum=0., flagged=False))


class TestPairedAlignment(unittest.TestCase):
    def test_display(self):
        x = np.arange(36*32*30, dtype=np.float32).reshape(36, 32, 30)
        m = geometry.axis_matrix((15., -5., 14.), 1.)
        im, meta = pipeline.fixed(x, m)
        self.assertEqual(im.GetSize(), (30, 32, 36))
        self.assertTrue(np.allclose(pipeline.check_frame(meta), [32.5, 10.5, 28.5]))
        with self.assertRaises(ValueError):
            pipeline.fixed(np.zeros_like(x), m)

    def test_paired_reference(self):
        with TemporaryDirectory() as d:
            src = Path(d)
            path = src / 'ref-01.nii'
            data = np.arange(32*40*24, dtype='f').reshape(32, 40, 24)
            mat = geometry.axis_matrix([0., -21., 8.], [.5, .5, .7])
            ni = nib.Nifti1Image(data, mat)
            ni.header.set_xyzt_units('mm')
            ni.set_sform(mat, 1)
            ni.set_qform(mat, 1)
            nib.save(ni, path)
            known = {path.name: dict(file_sha256=digest(path))}
            im, meta = pipeline.reference(src, known, 1)
            self.assertEqual(im.GetSize(), (16, 20, 24))
            self.assertTrue(np.allclose(meta['frame'], frames.to_sar(mat)))
            self.assertLess(meta['gap'], .0001)
            self.assertEqual(meta['shape'], list(data.shape[::-1]))
            known[path.name]['file_sha256'] = 'changed'
            with self.assertRaises(ValueError):
                pipeline.reference(src, known, 1)
            with self.assertRaises(ValueError):
                pipeline.supplied(src, {'../other': {}}, '../other')

    def test_consistency_and_seeds(self):
        row = fixture()
        pipeline.validate(row, 'example', 'item', 100)
        for where, label, value in [('target', 'gap', .03), ('target', 'shape', [12, 12]),
                    ('reverse', 'seed', 100), ('reverse', 'metric', np.inf),
                    ('forward', 'points', 0), ('display', 'center', [1., 2., 3.]),
                    ('forward', 'matrix', np.zeros((4, 4)).tolist()),
                    ('cycle', 'flagged', True), ('cycle', 'maximum', 2.)]:
            item = deepcopy(row)
            item[where][label] = value
            with self.subTest(field=label), self.assertRaises(ValueError):
                pipeline.validate(item, 'example', 'item', 100)
        for method, key in [('bad', 'item'), ('example', 'other')]:
            with self.assertRaises(ValueError):
                pipeline.validate(row, method, key, 100)

    def test_failures_are_records(self):
        row = fixture()
        row['reverse'] = None
        row['cycle'] = dict(center=None, maximum=None, flagged=True)
        pipeline.validate(row, 'example', 'item', 100)
        row['cycle']['flagged'] = False
        with self.assertRaises(ValueError):
            pipeline.validate(row, 'example', 'item', 100)
        row = dict(method='example', key='item', failure='display')
        pipeline.validate(row, 'example', 'item', 100)
        with self.assertRaises(ValueError):
            pipeline.validate(dict(row, forward={}), 'example', 'item', 100)
        with self.assertRaises(ValueError):
            pipeline.validate(dict(row, failure='other'), 'example', 'item', 100)
