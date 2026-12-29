"""Synthetic identity, oblique, failure and sensitivity cases for WHV-L2."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cortex import scan,geometry
from cortex.study import center_space as space


def sample(affine=None):
    source=np.eye(4) if affine is None else affine
    raw=np.arange(15*17*23,dtype='f').reshape(15,17,23)
    image,transform=geometry.display_grid(raw,source)
    a=np.zeros_like(image,'u1')
    a[2:-2,3:-2,2:-3]=2
    a[5:-5,3:9,4:8]=53
    a[8:9,4,6]=4
    native=geometry.reslice(a,transform,source,raw.shape,0)
    return raw,scan.Anatomy(image.astype('u1'),transform,a,native,source,{},'test')


class GridChecks(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.dest=self.root/space.FOLDER/'fields'
        self.dest.mkdir(parents=True)
        self.matrix=np.array([[.88,-.6,0,2],[.66,.8,0,-3],[0,0,-1.3,7],[0,0,0,1.]])

    def test_identity_permutation_and_rotation(self):
        for a in [np.eye(4),np.eye(4)[:,[2,0,1,3]],self.matrix,np.diag([1.5,1.,.9,1.])]:
            _,s=sample(a)
            with tempfile.TemporaryDirectory() as folder:
                stamp=space.receive(Path(folder),s)
                self.assertEqual(stamp,space.receive(Path(folder),s))
                v,affine=space.load(Path(folder),stamp['key'],a,stamp)
                np.testing.assert_array_equal(v,s.labels)
                np.testing.assert_array_equal(affine,s.display_frame)
                self.assertFalse((Path(folder)/'image.npy').exists())
                with np.load(Path(folder)/(stamp['key']+'.npz'),allow_pickle=False) as data:
                    self.assertEqual(data.files,['display'])

    def test_match_the_display_path_for_near_unit_grid(self):
        a=np.diag([1.000008,1.,1.,1.])
        _,s=sample(a)
        np.testing.assert_array_equal(s.display_frame,a)
        space.receive(self.dest,s)
        s.display_frame=np.diag([1.,.98,1.,1.])
        with self.assertRaises(ValueError):
            space.receive(self.dest,s)

    def test_observer_returns_same_unmodified_objects(self):
        raw,s=sample(self.matrix)
        obj=(s,object())
        def ok(data,a):
            return obj
        original=scan.analyze
        with patch.object(scan,'analyze',ok),patch.object(space,'ANALYZE',ok):
            with space.observe(self.dest):
                self.assertIs(obj,scan.analyze(raw,self.matrix))
                with self.assertRaises(ValueError),space.observe(self.dest):
                    pass
            self.assertIs(scan.analyze,ok)
        self.assertIs(scan.analyze,original)
        self.assertEqual(1,len(list(self.dest.glob('*.npz'))))

    def test_capture_errors_are_separate_from_image_failures(self):
        raw,s=sample()
        def ok(data,a):
            return (s,object())
        def unsupported(data,a):
            raise ValueError('Unsupported image')
        with patch.object(scan,'analyze',unsupported),patch.object(space,'ANALYZE',unsupported):
            with self.assertRaisesRegex(ValueError,'Unsupported image'),space.observe(self.dest):
                scan.analyze(raw,np.eye(4))
        with patch.object(scan,'analyze',ok),patch.object(space,'ANALYZE',ok):
            with patch.object(space,'receive',side_effect=ValueError('Save failed')):
                with self.assertRaisesRegex(RuntimeError,'Display capture failed'),space.observe(self.dest):
                    scan.analyze(raw,np.eye(4))
        self.assertFalse(list(self.dest.iterdir()))

    def test_nonmatching_fields_or_changed_files(self):
        _,s=sample(self.matrix)
        stamp=space.receive(self.dest,s)
        key=stamp['key']
        with self.assertRaises(ValueError):
            space.load(self.dest,key,np.eye(4),stamp)
        with self.assertRaises(ValueError):
            space.load(self.dest,key,self.matrix,dict(stamp,file='0'*64))
        s.original_labels[s.original_labels==2]=3
        with self.assertRaises(ValueError):
            space.receive(self.dest,s)
        path=space.location(self.dest,key)
        path.write_bytes(path.read_bytes()+b'x')
        with self.assertRaises(ValueError):
            space.load(self.dest,key,self.matrix,stamp)

    def test_physical_measurement_and_native_identity(self):
        a=np.zeros((6,7,8),'u1')
        a[0]=2
        a[1]=41
        a[2:4]=53
        a[4]=17
        a[5]=16
        volume,r=space.volumes(a,np.diag([1.,1.5,2.,1.]))
        self.assertAlmostEqual(volume[0],1008)
        self.assertAlmostEqual(volume[4],504)
        self.assertAlmostEqual(r[3],.5)
        self.assertAlmostEqual(r[1],1/3)
        row=dict(origin=dict(center='Besga'),ratios=r.tolist(),metrics=dict(ml=.336))
        s=space.changes(row,(a,np.eye(4),a,np.eye(4),True))
        self.assertTrue(s['same'])
        self.assertEqual(s['native'],s['display'])
        with self.assertRaises(ValueError):
            space.changes(row,(a,np.eye(4),a[::-1],np.eye(4),True))

    def test_oblique_coordinate_effect_and_signed_direction(self):
        _,s=sample(self.matrix)
        base,r=space.volumes(s.original_labels,self.matrix)
        row=dict(origin=dict(center='example'),ratios=r.tolist(),metrics=dict(ml=base[0]/1000))
        entry=space.changes(row,(s.original_labels,self.matrix,s.labels,s.display_frame,False))
        result=space.summary([entry,None])
        self.assertEqual((result['accepted'],result['failed'],result['aligned']),(1,1,0))
        self.assertFalse(entry['same'])
        self.assertAlmostEqual(result['mm3']['intracranial']['mean'],
                               np.count_nonzero(s.labels)-base[0],places=8)
        self.assertEqual(8,len(result['fraction']))
        self.assertEqual(9,len(result['mm3']))
        self.assertIsNone(result['fraction']['thalamus']['mean_absolute_relative'])
        self.assertNotIn('fraction',space.summary([None,None]))

    def test_stats_zeros_unbiased_deviation_and_quantiles(self):
        v=space.deltas(np.array([0.,1.,2.]),np.array([3.,1.,1.]))
        self.assertEqual((v['n'],v['zero_source'],v['zero_display']),(3,1,0))
        self.assertAlmostEqual(v['mean'],2/3)
        self.assertAlmostEqual(v['mean_absolute'],4/3)
        self.assertAlmostEqual(v['largest'],3.)
        self.assertAlmostEqual(v['p95'],2.8)
        self.assertAlmostEqual(v['source_sd'],1.)
        self.assertAlmostEqual(v['mean_absolute_relative'],.25)
        with self.assertRaises(ValueError):
            space.deltas(np.ones(2),np.ones(3))

    def test_no_archive_for_prior_or_failed_image(self):
        _,s=sample()
        ref=space.receive(self.dest,s)
        rows=[dict(accepted=True,origin=dict(center='Besga'),segmentation='a'*64),
              dict(accepted=False),
              dict(accepted=True,origin=dict(center='sample'),segmentation=ref['key'])]
        self.assertEqual(space.fields(self.root,rows),
                         [dict(key='a'*64,identity=True),None,ref])
        with self.assertRaises(ValueError):
            space.fields(self.root,rows[:-1])
