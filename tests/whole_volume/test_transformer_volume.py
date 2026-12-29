"""WHV-T2. Artificial landmarks, tissue cells, reflections and spatial ordering."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np

from cortex import geometry
from cortex.study import transformer_volume as image


def phantom():
    rng=np.random.default_rng(31)
    labels=np.zeros((49,61,55),'u1')
    positions=[]
    for j,k in enumerate((*image.LANDMARKS,17,53)):
        z=4+(j//6)*10
        y=11+(j//2%3)*14
        x=8+j%2*36
        labels[z-2:z+3,y-2:y+3,x-2:x+3]=k
        positions.append([z,y,x])
    raw=rng.integers(3,255,size=labels.shape).astype('f')
    a=geometry.axis_matrix([-14.,-53.,-33.],1.25)
    atlas=geometry.apply(a,np.array(positions[:17]))
    counts=[int((labels>0).any(axis=tuple(k for k in range(3) if k!=j)).sum()) for j in range(3)]
    row=dict(brain_axes=counts,coverage=dict(covered=counts[0]),metrics=dict(white=153,gray=76,fluid=22))
    return raw,labels,a,row,atlas


class TransformerInput(unittest.TestCase):
    def test_exact_landmarks_and_proper_rotation(self):
        _,labels,frame,_,atlas=phantom()
        measured=image.centres(*image.occupied(labels),frame)
        np.testing.assert_allclose(measured,atlas,atol=1.e-11)
        rot=np.array([[.8,-.6,0,25],[.6,.8,0,-13],[0,0,1.,6],[0.,0.,0.,1.]])
        moving=geometry.apply(rot,atlas)
        h,angle,rms=image.rigid(moving,atlas)
        np.testing.assert_allclose(h,np.linalg.inv(rot),atol=1.e-10)
        self.assertAlmostEqual(angle,math.degrees(math.acos(.8)))
        self.assertLess(rms,1.e-9)
        self.assertAlmostEqual(np.linalg.det(h[:3,:3]),1.)

    def test_reject_excessive_rotation_reflected_or_missing_anatomy(self):
        _,labels,frame,_,atlas=phantom()
        with self.assertRaises(image.Unsupported):
            image.rigid(atlas[:,[1,2,0]],atlas)
        with self.assertRaises(image.Unsupported):
            image.rigid(atlas*10,atlas)
        with self.assertRaises(image.Unsupported):
            image.centres(*image.occupied(labels[:,:,::-1]),frame)
        labels[labels==2]=0
        with self.assertRaises(image.Unsupported):
            image.centres(*image.occupied(labels),frame)

    def test_exact_voxel_corner_boundary(self):
        h=np.array([[.8,-.6,0,8],[.6,.8,0,15],[0,0,1.,-3],[0.,0.,0.,1.]])
        centres=np.array([[22,54,34],[6,18,-33],[4,87,22],[21,41,18]])
        grid,scale,margin=image.frame_for(centres,h)
        self.assertGreater(scale,1.)
        self.assertAlmostEqual(margin,2.)
        corners=geometry.apply(np.linalg.solve(grid,h),centres[:,None]+geometry.bounds((1,1,1)))
        self.assertAlmostEqual(np.max(np.abs(corners-47.5)),46.)
        with self.assertRaises(image.Unsupported):
            image.frame_for(centres*4,h)

    def test_las_coordinates_and_unmixed_token_order(self):
        signal=np.zeros(image.SHAPE)
        signal[19,41,85]=7.
        field=image.as_las(signal)
        self.assertEqual(field[10,41,19],7.)
        index=np.ravel_multi_index((0,2,1),(6,6,6))
        self.assertEqual(image.patch_counts(field)[index],7.)
        for k in [0,11,41,215]:
            i,j,t=np.unravel_index(k,(6,6,6))
            z=np.zeros(image.SHAPE)
            z[i*16+1,j*16+1,t*16+1]=1
            self.assertEqual(image.patch_counts(z)[k],1.)

    def test_conservation_matches_independent_oblique_integration(self):
        _,labels,_,_,_=phantom()
        coords,ids=image.occupied(labels)
        g=np.array([[.48,-.36,0,35],[.36,.48,0,5],[0,0,.7,22],[0,0,0,1.]])
        a=geometry.Projector(labels.shape,g,np.eye(4),image.SHAPE)
        self.assertFalse(a.axis)
        signal=(labels[tuple(coords.T)].astype('d')+8.)/16.
        planes,err=image.integrate(coords,ids,signal,g)
        original=np.where(labels>0,(labels.astype(float)+8)/16.,0.)
        for calculated,field in zip(planes,(original,labels>0,np.isin(labels,image.LOCAL)),strict=True):
            np.testing.assert_allclose(calculated,image.as_las(a.push(field)),rtol=2.e-6,atol=1.e-8)
        self.assertLess(err,1.e-10)

    def test_partial_subcells_and_missing_focus_stop(self):
        with self.assertRaises(ValueError):
            image.integrate(np.array([[96,1,4]]),np.array([17]),np.ones(1),np.eye(4))
        with self.assertRaises(image.Unsupported):
            image.integrate(np.array([[6,1,4]]),np.array([2]),np.ones(1),np.eye(4))

    def test_physical_input_is_independent_of_storage_order(self):
        x,labels,frame,row,atlas=phantom()
        result=image.build(x,labels,frame,row,atlas)
        order=(1,2,0)
        counts=[row['brain_axes'][j] for j in order]
        other=dict(row,brain_axes=counts,coverage=dict(covered=counts[0]))
        moved=image.build(x.transpose(order),labels.transpose(order),frame[:,[*order,3]],other,atlas)
        self.assertEqual(moved.properties['axes'],counts)
        np.testing.assert_allclose(result.image,moved.image,atol=1.e-6)
        np.testing.assert_allclose(result.weights,moved.weights,atol=1.e-12)
        self.assertAlmostEqual(result.weights.sum(),1.)
        self.assertEqual(result.image.dtype,np.float32)
        self.assertLess(result.properties['error'],1.e-10)
        self.assertEqual(result.properties['expansion'],1.)
        json.dumps(moved.properties,allow_nan=False)

    def test_failed_plane_count_and_wrong_input(self):
        raw,labels,frame,row,atlas=phantom()
        for bad in [dict(coverage=dict(covered=0)),dict(brain_axes=[0,0,0])]:
            with self.assertRaises(ValueError):
                image.build(raw,labels,frame,{**row,**bad},atlas)
        with self.assertRaises(ValueError):
            image.build(raw+np.nan,labels,frame,row,atlas)
        with self.assertRaises(ValueError):
            image.input_for(None,dict(accepted=False),None,atlas)

    def test_template_uses_checked_labels_and_full_coordinate_matrix_only(self):
        h=[[1.,0.,0.,0.],[0.,-1.,0.,232.],[0.,0.,-1.,196.],[0.,0.,0.,1.]]
        m=dict(mode='template',analysis=None,dims=[189,233,197],anatomy=True,transform=h)
        labels=np.arange(60,dtype='u1').reshape(3,4,5)
        with patch.object(image,'LABELS',image.native.pixel_hash(labels)),patch.object(
                image,'target',return_value='verified'):
            self.assertEqual(image.verified_field(m,labels),'verified')
            with self.assertRaises(ValueError):
                image.verified_field(dict(m,transform=h[:3]),labels)
            with self.assertRaises(ValueError):
                image.verified_field(m,labels[::-1])
            with self.assertRaises(ValueError):
                image.verified_field(dict(m,mode='scan'),labels)
