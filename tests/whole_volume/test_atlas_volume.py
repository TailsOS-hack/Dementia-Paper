"""Exercise the mask-only technical comparison without any released atlas."""
import unittest
import numpy as np
import SimpleITK as sitk
from cortex.study import atlas_volume as v


class Technical(unittest.TestCase):
    def test_source_frame(self):
        a=sitk.Image(7,9,13,sitk.sitkUInt8)
        a.SetSpacing((.3,.5,.9));a.SetOrigin((-4.,14.5,-.5))
        f=v.frame(a)
        np.testing.assert_allclose(f,np.array([[.9,0,0,-.5],[0,.5,0,14.5],
                                             [0,0,.3,-4.],[0,0,0,1.]]))
        a.SetDirection((-1.,0,0,0,1.,0,0,0,-1.))
        self.assertAlmostEqual(v.frame(a)[2,2],-.3)
        with self.assertRaises(ValueError):
            v.frame(sitk.Image(5,5,sitk.sitkUInt8))

    def test_whole_extent(self):
        a=np.zeros((110,100,120),np.float32)
        a[20:90,20:80,25:95]=500
        f=np.diag([1.,-1.,-1.,1.])
        for s in (1.,1.5):
            b,t=v.downsample(a,f,s)
            np.testing.assert_allclose(np.diag(t),[s,s,s,1])
            self.assertEqual(tuple(b.shape),tuple(np.ceil(np.array(a.shape)/s).astype(int)))
            self.assertAlmostEqual(float(b.max()),500.)
        with self.assertRaises(ValueError):
            v.downsample(a,f,1.1)

    @staticmethod
    def labels():
        # Five hippocampal subfields on each side but one coarse prediction.
        a,b,c,y=(np.zeros((8,10,21),np.uint8) for i in range(4))
        for j,code in enumerate([1,2,4,5,6]):
            a[1,j,3]=100+code
            a[1,j,17]=code
            y[1,j,3]=17
            y[1,j,17]=53
        b[2,1,4]=26;b[2,1,16]=126;y[2,1,4]=18;y[2,1,16]=54
        c[3:6,4,5]=(1,2,3)
        c[3:6,4,15]=(4,5,6)
        y[4:6,4,5]=(13,10)
        y[4:6,4,15]=(52,49)
        return [a,b,c],y

    def test_references(self):
        labels,mask=self.labels()
        a,b,c=labels
        row=v.extract_regions(a,0)['hippocampus']
        self.assertEqual([len(side) for side in row],[5,5])
        np.testing.assert_array_equal(row[0],np.argwhere(mask==17))
        np.testing.assert_array_equal(row[1],np.argwhere(mask==53))
        for k,wrong in [(0,b),(1,c),(2,a)]:
            with self.assertRaises(ValueError):
                v.extract_regions(wrong,k)
        a[a==101]=0
        with self.assertRaises(ValueError):
            v.extract_regions(a,0)

    def test_aggregation(self):
        labels,mask=self.labels()
        coarse=mask.copy();coarse[1,:,3]=0
        data={'fine':({},mask,np.eye(4)),'coarse':({},coarse,np.eye(4))}
        def truth(k):
            return np.eye(4),v.extract_regions(labels[k],k)
        full=v.comparison(data,truth)
        self.assertEqual(len(full['coarse']),4)
        for ref in full['fine'].values():
            for side in ['left','right','both']:
                self.assertAlmostEqual(ref[side]['dice'],1)
            self.assertEqual(ref['both']['crossed_dice'],0)
        only=v.comparison({**data,'coarse':({},None,None)},truth)
        summary=v.estimates([full,only,{},only,full])
        self.assertEqual(summary['matched'],2)
        self.assertEqual(summary['results']['fine']['n'],4)
        self.assertAlmostEqual(summary['coarse_minus_fine']['hippocampus']['mean'],-1/3)
        side=summary['results']['coarse']['regions']['hippocampus']['left']
        self.assertEqual(side['empty'],2)
        self.assertEqual(side['centroid_mm'],dict(n=0,missing=2,mean=None))
        self.assertEqual(side['dice'],dict(n=2,missing=0,mean=0.))
        self.assertEqual(v.estimates([{}]*5)['largest_integral_error'],None)
        with self.assertRaises(ValueError):
            v.estimates([full]*4)

    def test_schedule_and_means(self):
        self.assertEqual(len(set(v.key(*pair) for pair in v.SCHEDULE)),10)
        for idx,res in [(False,'fine'),(3.,'coarse'),(1,'extra'),(5,'fine'),(-1,'fine')]:
            with self.assertRaises(ValueError):
                v.key(idx,res)
        with self.assertRaises(ValueError):
            v.mean([None,1.,np.nan])
