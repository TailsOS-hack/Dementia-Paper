"""Fictional exact-axis arrays in all four formats. No private data or weights."""
from io import BytesIO
from itertools import product
from unittest import TestCase
from zipfile import ZipFile

import numpy as np
from pydicom import dcmread
from pydicom.uid import ExplicitVRLittleEndian,ImplicitVRLittleEndian

from cortex import dicom_io,geometry,sensitivity
from cortex.study import frame_fixture as fx


def sample():
    a=(17+41*np.arange(9*11*13,dtype=int)).reshape(9,11,13)
    a[:,0,0]=0
    a[-1,1,1]=65535
    return a.astype('f')


class FixtureTests(TestCase):
    def test_signed_permutations(self):
        jobs=fx.schedule()
        items=[t for row in jobs for t in row]
        self.assertEqual((len(items),len(set(items))),(96,96))
        rotations=set()
        for i,row in enumerate(jobs):
            for k,r,kind in row:
                q=fx.rotations(k)[r]
                self.assertEqual(np.linalg.det(q),1)
                self.assertEqual(abs(q[k,0]),1)
                self.assertEqual(q[:,0] @ q[:,2],0)
                self.assertEqual(kind,(i+i//8+k)%4)
                rotations.add(tuple(q.ravel()))
        self.assertEqual(len(rotations),24)

    def test_reconstruct_every_combination(self):
        a=sample()
        for k,r,kind in product(range(3),range(8),range(4)):
            with self.subTest(axis=k,rotation=r,storage=kind):
                q=fx.rotations(k)[r]
                payload=fx.encode(a,q,kind)
                raw,m,meta=dicom_io.read_scan(payload)
                fx.verify_pixels(a,q,raw,m,meta)
                display,frame=geometry.display_grid(raw,m)
                np.testing.assert_array_equal(display,a)
                transform=np.linalg.solve(frame,m)
                fx.verify_corners(a,q,raw,transform)
                # Explicit index enumeration is independent of transpose/flip.
                ijk=np.indices(raw.shape,dtype=int).reshape(3,-1)
                canonical=(q @ ijk+(np.minimum(q,0) @ -(np.array(raw.shape)-1))[:,None])
                np.testing.assert_array_equal(raw.ravel(),a[tuple(canonical)])
                restored=geometry.reslice(a,frame,m,raw.shape,0)
                np.testing.assert_array_equal(restored,raw)

    def test_storage_variants_and_metadata(self):
        for kind in range(4):
            data=fx.encode(sample(),np.eye(3,dtype=int),kind)
            if kind<2:
                with ZipFile(BytesIO(data)) as z:
                    ds=[dcmread(BytesIO(z.read(n))) for n in z.namelist()]
                self.assertEqual(len(ds),9)
                self.assertEqual(len({x.SOPInstanceUID for x in ds}),9)
                self.assertEqual([int(x.InstanceNumber) for x in ds],list(range(1,10)))
                locations=[float(x.ImagePositionPatient[-1]) for x in ds]
            else:
                d=dcmread(BytesIO(data))
                ds=[d]
                self.assertEqual(int(d.NumberOfFrames),9)
                locations=[float(t.PlanePositionSequence[0].ImagePositionPatient[-1])
                           for t in d.PerFrameFunctionalGroupsSequence]
                self.assertEqual(d.PixelRepresentation,int(kind==3))
                if kind==3:
                    self.assertTrue(all(x.PixelValueTransformationSequence[0].RescaleIntercept==32768
                                        for x in d.PerFrameFunctionalGroupsSequence))
            self.assertNotEqual(locations,sorted(locations))
            if kind in (1,2):
                self.assertEqual(locations,sorted(locations,reverse=True))
            syntax=ImplicitVRLittleEndian if kind==1 else ExplicitVRLittleEndian
            for d in ds:
                self.assertEqual(d.file_meta.TransferSyntaxUID,syntax)
                for key in ('PatientName','PatientID','StudyDate','PatientBirthDate','AccessionNumber',
                            'InstitutionName','SeriesDescription'):
                    self.assertNotIn(key,d)

    def test_refuse_incompatible(self):
        a=sample()
        for m in [np.diag([-1,1,1]),np.eye(2),np.eye(3)*2,np.zeros((3,3))]:
            with self.assertRaises(ValueError):
                fx.encode(a,m,1)
        for x in [a-.1,a-1,a+1,a*0.,a[0]]:
            with self.assertRaises(ValueError):
                fx.encode(x,np.eye(3),0)
        with self.assertRaises(ValueError):
            fx.plane_order(10,4)
        with self.assertRaises(ValueError):
            fx.rotations(3)

    def test_detect_coordinate_and_data_errors(self):
        a=sample()
        q=fx.rotations(2)[5]
        raw,m,t=dicom_io.read_scan(fx.encode(a,q,3))
        fx.verify_pixels(a,q,raw,m,t)
        for v,matrix,meta in [(raw[::-1],m,t),(raw,m,dict(t,sequence='unknown')),
                              (raw.copy(),m,dict(t,inspection=['contrast'])),
                              (raw.copy(),np.eye(4),t)]:
            with self.assertRaises(ValueError):
                fx.verify_pixels(a,q,v,matrix,meta)
        x=fx.index_map(q,a.shape)
        fx.verify_corners(a,q,raw,x)
        x[2,3]+=1
        with self.assertRaises(ValueError):
            fx.verify_corners(a,q,raw,x)

    def test_profile_oracle(self):
        shape=(23,17,21)
        mask=np.random.default_rng(6).uniform(size=shape)>.33
        mask[0]=mask[:,1]=mask[:,:,2]=False
        grid=geometry.axis_matrix([-3.8,-3.1,-2.8],[2.75,3.,2.25])
        gradient=np.random.default_rng(52).normal(size=(12,9,13)).astype('f')
        reference=fx.independent_profile(gradient,mask,grid)
        for k in range(3):
            for q in fx.rotations(k):
                native=fx.reorder(mask,q)
                frame=fx.index_map(q,shape)
                source=geometry.Projector(native.shape,frame,grid,gradient.shape)
                got=sensitivity.profile(source,gradient,native,source.push(native))
                step=int(q[k,0])
                pixels,mass=reference[k]
                np.testing.assert_array_equal(got['pixels'],pixels[::step])
                np.testing.assert_allclose(got['shares'],mass[::step],rtol=0,atol=1e-7)
        with self.assertRaises(ValueError):
            fx.independent_profile(gradient,mask,grid.T)

    def test_simple_analytic_profile(self):
        a=np.ones((5,6,7),dtype=bool)
        z=np.zeros_like(a,dtype='d')
        z[0,4,3]=-2.
        z[2,4,3]=1.
        x=fx.independent_profile(z,a,np.eye(4))
        np.testing.assert_allclose(x[0][1],[2/3,0,1/3,0,0])
        self.assertEqual(x[1][1][4],1.)
        self.assertEqual(x[2][1][3],1.)
        self.assertTrue(all(np.all(xi[1]==0.) for xi in fx.independent_profile(z*0,a,np.eye(4))))
