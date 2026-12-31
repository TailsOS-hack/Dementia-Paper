"""WHV-V5 regression checks. All image bytes are synthetic."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import zipfile

import numpy as np
import pydicom

from cortex.study import phantom_geometry as geom, phantom_source as src, phantom_reader as test
from test_nominal_thickness import classic
from test_series_scope import bundle


def artificial(n,thick=1.,oblique=False):
    if not oblique:
        return zipfile.ZipFile(BytesIO(classic([thick]*n)))
    with artificial(n) as a:
        docs=[]
        for f in a.namelist():
            d=pydicom.dcmread(BytesIO(a.read(f)))
            z=float(d.ImagePositionPatient[2])
            d.ImageOrientationPatient=[0.,.8,.6,0.,-.6,.8]
            d.ImagePositionPatient=[-100.+z,100.,-10.]
            d.RescaleSlope=1.25
            d.RescaleIntercept=-21
            d.add_new(0x00280120,'US',0)
            docs.append(d)
        return zipfile.ZipFile(BytesIO(bundle(docs)))


def group(z):
    objs=[]
    keys=set()
    for name in z.namelist():
        key,_,kind,n,pad=src.identify(z.read(name))
        if kind!='classic':
            raise AssertionError('Unexpected fixture')
        keys.add(key)
        objs.append(src.Object(name,n,pad))
    if len(keys)!=1:
        raise AssertionError('Mixed test volumes')
    return objs


class Decoder(TestCase):
    def test_full_physical_comparison(self):
        for oblique in (True,False):
            with TemporaryDirectory() as folder, artificial(6,oblique=oblique) as z:
                r=test.evaluate(z,group(z),Path(folder))
                self.assertEqual(r['status'],'volume')
                self.assertTrue(r['invariant'])
                self.assertEqual(r['edits'],dict(removed='rejected',repeated='rejected'))
                self.assertEqual(r['detail']['voxels'],6*70*68)
                self.assertEqual(r['detail']['disagreement'],0)
                self.assertLess(r['detail']['max_corner_mm'],.0001)
                self.assertEqual(list(Path(folder).iterdir()),[])

    def test_inspection_and_short_input(self):
        with TemporaryDirectory() as folder:
            for n,thick,kind in ((1,1.,'single'),(2,1.,'volume'),(3,3.,'restricted')):
                with artificial(n,thick) as z:
                    r=test.evaluate(z,group(z),Path(folder))
                    self.assertEqual(r['status'],kind)
                    self.assertEqual('edits' in r,n>=3)
                    if thick>2:
                        self.assertEqual(r['flags'],['thickness'])

    def test_no_arbitrary_zips(self):
        with artificial(4) as z:
            with self.assertRaises(ValueError):
                src.inventory(z)
            with self.assertRaises(ValueError):
                src.groups(z,{},'new')

    def test_real_padding_and_scaling_tolerance(self):
        a=np.asarray([-2.,0.,3.,22.,2000.,4000.])
        b=np.asarray([-2.,0.,0.,22.00011,2000.001,4000.01])
        self.assertEqual(geom.residual(a,b,(0,3))[0],1)
        self.assertEqual(geom.residual(a,b,None)[0],2)
        with self.assertRaises(ValueError):
            geom.residual(a,b[:,None],None)
        with self.assertRaises(ValueError):
            geom.residual(a,np.full_like(b,np.nan),None)

    def test_catches_reordering_and_shift(self):
        with artificial(5) as z, TemporaryDirectory() as folder:
            g=group(z)
            a=test.outcome(z,g)
            pixels,matrix,meta=a[2]
            self.assertFalse(test.equivalent(a,('volume',None,(pixels[::-1],matrix,meta))))
            self.assertFalse(test.equivalent(a,('restricted',None,a[2])))
            shifted=matrix.copy()
            shifted[0,0]+=.03
            self.assertFalse(test.equivalent(a,('volume',None,(pixels,shifted,meta))))
            d,_=geom.check(z,g,folder,pixels[::-1],shifted)
            self.assertGreater(d['max_corner_mm'],.1)
            self.assertGreater(d['disagreement'],0)
            self.assertTrue(test.equivalent(('rejected','first',None),('rejected','second',None)))

    def test_summary_and_stop_conditions(self):
        row=dict(planes=7,status='restricted',invariant=True,flags=['thickness'],
                 edits={'removed':'rejected','repeated':'restricted'},
                 detail=dict(voxels=7*20,max_corner_mm=.01,max_intermediate_mm=.001,
                             disagreement=0,max_absolute=.00001))
        stats=dict(series=2,planes=8)
        value=test.summarize([row,dict(planes=1,status='single',invariant=True)],stats)
        test.postcheck({'A':value})
        for key,item in (('stable',1),('frame_failures',1),('inside_failures',1),
                         ('disagreement',1),('edits',{'removed':{'volume':1}})):
            with self.assertRaises(ValueError):
                test.postcheck({'A':{**value,key:item}})
        with self.assertRaises(ValueError):
            test.summarize([row],stats)

    def test_independent_whole_volume_and_tagged_series(self):
        from cortex.study import phantom_audit as audit
        from test_series_scope import encode
        for marker in ('YES','NO'):
            archive=BytesIO()
            with zipfile.ZipFile(archive,'w') as target, artificial(6) as current:
                for i,f in enumerate(current.namelist()):
                    d=pydicom.dcmread(BytesIO(current.read(f)))
                    d.PatientIdentityRemoved=marker
                    target.writestr('mock/data/mrbias_testset_A/demo/'+str(i),encode(d))
            with TemporaryDirectory() as temp,zipfile.ZipFile(archive) as z:
                groups=audit.collect(z,z.namelist(),'A')
                self.assertEqual(len(groups),1)
                self.assertTrue(all(v[1]==(marker=='NO') for v in groups[0]))
                raw=audit.archive(z,z.namelist()[::2]+z.namelist()[1::2])
                if marker=='NO':
                    with self.assertRaisesRegex(test.dicom_io.DicomError,'identifiable'):
                        test.dicom_io.read_scan(raw)
                else:
                    a,m,_=test.dicom_io.read_scan(raw)
                    n,error=audit.geometry(z,groups[0],temp,a,m)
                    self.assertEqual(n,a.size)
                    self.assertLess(error,.0001)
                self.assertEqual(list(Path(temp).iterdir()),[])
