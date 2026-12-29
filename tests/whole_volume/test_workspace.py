"""No private checkpoints or study scans are needed for these integration checks."""
from types import SimpleNamespace
from unittest import TestCase, mock
import unittest
import numpy as np
from cortex import scene
from cortex.inference import Explanation


class WorkspaceTest(TestCase):
    def setUp(self):
        volume=np.indices((64,64,64),dtype='f')[0].copy()
        labels=np.ones_like(volume,dtype='u1')
        self.raw=(volume,np.eye(4),{'slices':64,'rows':64,'columns':64})
        self.seg=SimpleNamespace(display=volume.astype('u1'),labels=labels,original_labels=labels,
                                 names={},original_to_display=lambda:np.eye(4),
                                 to_display=lambda x,c:x.copy())
        self.case=SimpleNamespace(coverage=dict(brain=64,covered=64,acquired=64,background=0),
                                  metrics={'ml':1310},features=np.ones((10,64,64,64),dtype='f'),
                                  projector=SimpleNamespace(grid=np.diag([3.25]*3+[1])))

    def model(self,flat=False):
        signed=-np.indices(self.raw[0].shape,dtype='f')[1]
        if flat:
            signed.fill(0.)
        result=Explanation(.38,.51,False,[],signed,np.array([]),(16,16,16),0.)
        return SimpleNamespace(arm='E',explain=lambda x:result,fingerprint='dummy')

    def inspect(self,model,refuse=False):
        with mock.patch.object(scene,'read_scan',return_value=self.raw), \
             mock.patch.object(scene,'isolate',return_value=self.seg), \
             mock.patch.object(scene,'prepare',return_value=self.case,
                               side_effect=ValueError('Partial acquisition.') if refuse else None), \
             mock.patch.object(scene,'ROOT',new=scene.Path('nonexistent-assets')):
            return scene.decode(scene.build(b'',detail=False,ensemble=model))

    def test_missing_weights_preserves_anatomy(self):
        meta,arrays=self.inspect(None)
        self.assertTrue(meta['anatomy'])
        self.assertFalse(meta['heat'])
        self.assertIsNone(meta['analysis'])
        self.assertTrue(arrays['original'].any())
        self.assertIn('unavailable',meta['warnings'][0])

    def test_reject_quality_keeps_view(self):
        meta,arrays=self.inspect(self.model(),True)
        self.assertTrue(meta['anatomy'])
        self.assertIsNone(meta['analysis'])
        self.assertIsNone(meta['coverage'])
        self.assertFalse(arrays['heat'].any())
        self.assertIn('Partial acquisition.',meta['warnings'])

    def test_blank_heat(self):
        meta,arrays=self.inspect(self.model(True))
        self.assertEqual(meta['analysis']['p'],.38)
        self.assertFalse(meta['heat'])
        self.assertFalse(arrays['heat'].any())

    def test_leave_one_seed_checks_fixed_calibration(self):
        from scipy.special import expit
        raw=[-1.,.5,1.1]
        ensemble=SimpleNamespace(slope=.5,offset=-.1,threshold=.48)
        result=SimpleNamespace(raw=raw,probability=float(expit(np.mean(raw)*.5-.1)),called_ad=True)
        check=scene.member_sensitivity(result,ensemble)
        self.assertAlmostEqual(check['low'],float(expit(-.25*.5-.1)))
        self.assertAlmostEqual(check['high'],float(expit(.8*.5-.1)))
        self.assertEqual(check['changes'],1)
        result.probability=.55
        with self.assertRaises(ValueError):
            scene.member_sensitivity(result,ensemble)

    def test_class_sign_and_parity(self):
        meta,arrays=self.inspect(self.model())
        self.assertEqual(meta['analysis']['target'],'CN')
        self.assertEqual(meta['analysis']['error'],0.)
        self.assertEqual(meta['coverage']['covered'],64)
        self.assertEqual(meta['analysis']['peak'],[0,63,0])
        self.assertTrue(meta['heat'])
        self.assertEqual(arrays['heat'][0,63,0],255)
        self.assertEqual(arrays['heat'][0,0,0],0)

    def test_axis_roundoff_display_only(self):
        from cortex.geometry import Projector,axis_matrix
        source=np.ones((160,20,19),dtype='f')
        matrix=np.diag([1.,-1.,-1.,1.])
        target=axis_matrix([-16.,-19.,-18.],3.25)
        ref=Projector(source.shape,np.eye(4),target).push(source)
        matrix[:3,3]=[0.,19.,18.]
        rev=Projector(source.shape,matrix,target).push(source[:,::-1,::-1])
        self.assertTrue(np.array_equal(scene.display_mask(ref),scene.display_mask(rev)))
        data=np.array([0.,7e-15,.00001,1.],dtype='f')
        original=data.copy()
        self.assertEqual(scene.display_mask(data).tolist(),[False,False,True,True])
        self.assertTrue(np.array_equal(original,data))

    def test_gradient_failure_hides_prediction(self):
        model=self.model()
        model.explain=mock.Mock(side_effect=ValueError('mismatch'))
        meta,_=self.inspect(model)
        self.assertIsNone(meta['analysis'])
        self.assertFalse(meta['heat'])


if __name__=='__main__':
    unittest.main()
