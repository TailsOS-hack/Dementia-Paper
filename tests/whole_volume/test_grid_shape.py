"""Physical moment checks for the paired anatomical grids."""
from itertools import permutations, product
from math import pi
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from cortex.study import center_space as fields, grid_shape as shape


def fields_fixture():
    a=np.zeros((26,22,41),dtype='u1')
    a[1:-1,2:-3,2:-5]=2
    a[7:16,3:5,5:8]=17
    a[8:14,4:9,10:17]=53
    a[4:15,8:12,24:28]=18
    a[15:20,9:12,13:24]=54
    a[2:15,11:17,2:12]=3
    a[6:9,3:4,6:8]=5
    m=np.eye(4)
    v,f=fields.volumes(a,m)
    row=dict(accepted=True,origin=dict(center='Besga'),ratios=f.tolist(),metrics=dict(ml=v[0]/1000))
    return row,(a,m,a,m,True)


class PhysicalMoments(unittest.TestCase):
    def setUp(self):
        self.x=np.argwhere(np.random.default_rng(1257).random((9,17,5))>.4)
        self.a=Rotation.from_euler('xyz',[.31,-.44,1.21]).as_matrix() * np.array([.75,.9,1.6])

    def test_rectangular_solid(self):
        dims=np.array([5,7,12])
        vox=np.array([.8,.4,.7])
        xyz=np.argwhere(np.ones(dims))
        v,c=shape.physical(xyz,np.diag(vox))
        self.assertAlmostEqual(v,np.prod(dims*vox),11)
        np.testing.assert_allclose(c,np.diag((dims*vox)**2/12),rtol=1e-12)
        logs=shape.descriptor(v,c)
        np.testing.assert_allclose(logs[:2],np.log([4/2.8,8.4/4]),atol=1.e-12)

    def test_gaussian_quadrature(self):
        # Two interior quadrature points integrate each second moment exactly.
        offset=np.array(list(product([-1,1],repeat=3)))/np.sqrt(12)
        xyz=(self.x[:,None]+offset[None]).reshape(-1,3)
        physical=np.column_stack([sum(self.a[j,k]*xyz[:,k] for k in range(3)) for j in range(3)])
        v,c=shape.physical(self.x,self.a)
        reference=np.cov(physical+[-13.2,10.4,7.1],rowvar=False,bias=True)
        np.testing.assert_allclose(c,reference,rtol=1.e-12,atol=1.e-12)
        self.assertAlmostEqual(v,len(self.x)*.75*.9*1.6,10)
        centered=np.cov(self.x @ self.a.T,rowvar=False,bias=True)
        self.assertGreater(np.linalg.norm(c-centered),.1)

    def test_subdivision(self):
        v,c=shape.physical(self.x,self.a)
        for s in [(2,2,2),(3,1,2),(1,3,1),(2,4,3)]:
            shifts=np.array(list(product(*map(range,s))))
            points=(self.x[:,None]*s+shifts).reshape(-1,3)
            volume,matrix=shape.physical(points,self.a/np.array(s))
            self.assertAlmostEqual(v,volume,9)
            np.testing.assert_allclose(matrix,c,atol=1.e-11,rtol=1.e-12)
            np.testing.assert_allclose(shape.descriptor(volume,matrix),shape.descriptor(v,c),atol=1e-11)

    def test_rotation_scale_reflection_translation(self):
        original=shape.descriptor(*shape.physical(self.x,self.a))
        for j,q in enumerate(Rotation.random(30,random_state=8321).as_matrix()):
            q[1]*=(-1)**j
            a=(q @ self.a)*(.3+j*.07)
            np.testing.assert_allclose(shape.descriptor(*shape.physical(self.x+21,a)),original,atol=1.e-12)
        for perm in permutations(range(3)):
            for signs in product((-1,1),repeat=3):
                x=40+self.x[:,perm]*np.array(signs)
                v,c=shape.physical(x,self.a[:,perm]*np.array(signs))
                np.testing.assert_allclose(shape.descriptor(v,c),original,atol=1.e-12)

    def test_shear_and_fill(self):
        base=shape.descriptor(*shape.physical(self.x,self.a))
        for q in (np.array([[1,2,0],[.1,2,3],[0,0,1]]),np.diag([3,.51,-.19])):
            current=shape.descriptor(*shape.physical(self.x,q @ self.a))
            self.assertGreater(abs(base[0]-current[0])+abs(base[1]-current[1]),.05)
            self.assertAlmostEqual(base[2],current[2],11)
        axes=np.array([1.2,2.4,6.3])
        v=4*pi/3*axes.prod()
        c=np.diag(axes**2/5)
        self.assertAlmostEqual(shape.descriptor(v,c)[2],0.,12)
        with self.assertRaisesRegex(ValueError,'ellipsoid'):
            shape.descriptor(v*1.001,c)

    def test_bad_inputs(self):
        for x in (self.x[:0],self.x.astype(float),-self.x,self.x[:,:2],np.array([1,3,4])):
            with self.assertRaises(ValueError):
                shape.physical(x,self.a)
        for a in (np.zeros((3,3)),np.eye(4),np.full((3,3),np.nan),np.diag([1.,1.,1.e-8])):
            with self.assertRaises(ValueError):
                shape.physical(self.x,a)
        for c in (np.diag([0.,1.,2.]),np.eye(2),np.triu(np.ones((3,3)))):
            with self.assertRaises(ValueError):
                shape.descriptor(2.,c)


class PairSupport(unittest.TestCase):
    def test_equal(self):
        row,pair=fields_fixture()
        v,reason=shape.paired(row,pair,fields.changes(row,pair))
        self.assertIsNone(reason)
        self.assertEqual(v.shape,(2,11))
        np.testing.assert_array_equal(v[0],v[1])
        self.assertTrue((v[:,[7,10]]<0).all())

    def test_swapping_sides(self):
        row,pair=fields_fixture()
        v,_=shape.paired(row,pair,fields.changes(row,pair))
        a,m,*_=pair
        x=a.copy()
        for i,j in shape.LABELS:
            x[a==i],x[a==j]=j,i
        reversed_pair=(x,m,x,m,True)
        u,_=shape.paired(row,reversed_pair,fields.changes(row,reversed_pair))
        np.testing.assert_array_equal(v,u)

    def test_axis_swap_on_native(self):
        row,pair=fields_fixture()
        row['origin']['center']='Other'
        a,m,*_=pair
        t=m.copy()
        t[:3,:3]=t[:3,[2,0,1]]
        t[:3,3]=[0,a.shape[1]-1,0]
        t[1,2]*=-1
        moved=(np.transpose(a[:,::-1],(2,0,1)),t,a,m,True)
        fields.check_grid(moved[0],a,m,t)
        v,_=shape.paired(row,moved,fields.changes(row,moved))
        np.testing.assert_allclose(v[0],v[1],atol=1.e-12)

    def test_support_floor(self):
        for n in (0,1,9,10):
            r,p=fields_fixture()
            labels,m,*_=p
            indices=np.argwhere(labels==17)[n:]
            labels[tuple(indices.T)]=2
            r['ratios']=fields.volumes(labels,m)[1].tolist()
            result,reason=shape.paired(r,p,fields.changes(r,p))
            self.assertEqual(reason,'both' if n<10 else None)
            self.assertEqual(result is None,n<10)

    def test_omissions(self):
        r,p=fields_fixture()
        with self.assertRaisesRegex(ValueError,'L2'):
            shape.paired(r,p,{})
        r['accepted']=False
        self.assertEqual(shape.paired(r,None,None),(None,'upstream'))
        with self.assertRaises(ValueError):
            shape.paired(r,p,None)
