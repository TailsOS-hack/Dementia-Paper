"""Synthetic direction, sensitivity, and completeness checks for L1S."""
import itertools
import json
import unittest

import numpy as np
import torch

from cortex import geometry,sensitivity
from cortex.study import center_planes as audit,center_explain as probe,center_networks as nets
from cortex.study import center_lock as lock


def grid(affine):
    mask=np.zeros((19,18,20),bool)
    mask[2:17,3:16,2:19]=True
    mask[7,:,:]=False
    mask[11,6,7:]=False
    mask[16,2,1]=True
    g=geometry.make_grid(mask,affine)
    p=geometry.Projector(mask.shape,affine,g)
    return p,mask,p.push(mask)


def transforms():
    a=np.eye(4)
    a[:3,:3]=[[.8,-.6,0],[.6,.8,0],[0,0,1.]]
    for z in [np.eye(4),a]:
        for axes in itertools.permutations([0,1,2]):
            yield z[:,[*axes,3]]@np.diag([-1.25,.94,-1.11,1.])


class PlaneCheck(unittest.TestCase):
    def test_s1_matches_all_orthogonal_oblique_and_permuted_axes(self):
        rng=np.random.default_rng(2027)
        for a in transforms():
            p,m,r=grid(a)
            g={'A':rng.normal(size=p.target).astype('f'),'B':np.ones(p.target,'f')}
            axes,records=audit.profiles(p,g,m,r)
            audit.compare(p,g,m,r,records)
            for j in range(3):
                order=[j]+[i for i in range(3) if i!=j]
                b=a[:,order+[3]]
                u=m.transpose(order)
                q=geometry.Projector(u.shape,b,p.grid)
                self.assertEqual(axes[j]['acquired'],u.shape[0])
                self.assertEqual(axes[j]['physical'],audit.NAMES[np.argmax(np.abs(a[:3,j]))])
                for k,v in g.items():
                    ref=sensitivity.profile(q,v,u,r)
                    w=records[k][j]
                    self.assertEqual(ref['brain'],axes[j]['brain'])
                    self.assertEqual(w['frames_for_90'],ref['frames_for_90'])
                    self.assertEqual(w['active'],ref['active'])
                    self.assertAlmostEqual(w['total'],ref['total'],places=9)

    def test_native_impulses_independent_of_transpose_implementation(self):
        for a in list(transforms())[::6]:
            p,m,_=grid(a)
            g=np.random.default_rng(9).normal(size=p.target).astype('f')
            # Small disconnected set with positive and negative derivatives.
            mask=np.zeros_like(m)
            pts=[(3,7,5),(10,4,2),(14,7,16),(4,6,11),(4,9,10)]
            expected=[np.zeros(n) for n in mask.shape]
            signed=0.
            for pt in pts:
                self.assertTrue(m[pt])
                mask[pt]=True
                u=np.zeros_like(m,'f')
                u[pt]=1
                value=float((p.push(u).astype('d')*g).sum())
                signed+=value
                for j,bin_id in enumerate(pt):
                    expected[j][bin_id]+=abs(value)
            actual,bins=(audit.intervals(p,g,mask) if p.axis else
                         audit.subcells(p,{'V':g},mask)['V'])
            self.assertAlmostEqual(signed,actual,places=7)
            for v,w in zip(expected,bins,strict=True):
                np.testing.assert_allclose(v,w,rtol=3.e-6,atol=2.e-8)

    def test_sparse_and_dense_planes_depend_on_direction(self):
        p,m,r=grid(np.eye(4)[[2,0,1,3]])
        sparse=np.zeros_like(r)
        sparse[31]=1
        axes,out=audit.profiles(p,dict(A=sparse,V=np.ones_like(r)),m,r)
        full=out['V']
        z=out['A']
        self.assertEqual(axes[0]['physical'],'AP')
        self.assertLess(z[1]['active'],axes[1]['brain'])
        self.assertGreater(z[0]['active'],z[1]['active'])
        self.assertEqual([e['brain'] for e in axes],[e['active'] for e in full])

    def test_zero_trace_no_calibration_or_no_class_call(self):
        p,m,r=grid(np.eye(4))
        g={'A':np.zeros_like(r),'E':np.ones_like(r)}
        axes,out=audit.profiles(p,g,m,r)
        calls=dict(A=False,B=False,E=True,V=False)
        row=dict(axes=axes,accepted=True,interval=True,results=out,decisions=calls)
        a=audit.group([row,dict(accepted=False)])
        self.assertEqual((a['accepted'],a['excluded']),(1,1))
        self.assertEqual(a['models']['V']['uncalibrated'],1)
        self.assertEqual(a['models']['B']['stack']['failed'],1)
        self.assertEqual(a['models']['A']['stack']['zero'],1)
        self.assertIsNone(a['models']['A']['SI']['median_frames_for_90'])
        self.assertEqual(a['models']['E']['RL']['all_active_scans'],1)
        self.assertEqual(a['models']['A']['decisions'],0)
        self.assertEqual(a['models']['E']['decisions'],1)
        self.assertEqual(audit.group([dict(accepted=False)])['models']['E']['scores'],0)
        self.assertEqual(audit.profiles(p,{},m,r)[1],{})
        json.dumps(a,allow_nan=False)

    def test_failed_identity_or_bad_measurement_stops_summary(self):
        p,m,r=grid(np.eye(4))
        g=np.ones_like(r)
        for z in [r[::-1,:5],r*2,r+np.nan]:
            with self.assertRaises(ValueError):
                audit.profiles(p,{'E':g},m,z)
        with self.assertRaises(ValueError):
            audit.profiles(p,{'E':g+np.nan},m,r)
        with self.assertRaises(ValueError):
            audit.profiles(p,{'E':g},m&False,r)
        _,result=audit.profiles(p,{'E':g},m,r)
        result['E'][0]['active']+=1
        with self.assertRaises(ValueError):
            audit.compare(p,{'E':g},m,r,result)

    def test_scores_exact_then_transpose_or_missing(self):
        torch.manual_seed(34)
        torch.set_num_threads(2)
        p,m,r=grid(np.eye(4))
        x=np.zeros((10,*r.shape),'f')
        x[1]=r
        x[0]=r*.7
        x[5]=r*.1
        heads={}
        reference={}
        for k in audit.KINDS:
            models=[nets.model(k) for _ in range(3)]
            cfg=dict(slope=None if k=='B' else 1.,offset=0.,threshold=.51 if k=='V' else None)
            heads[k]=probe.Predictor(models,k,cfg)
            # The actual L1 seal evaluates CPU logits under no_grad.
            with torch.no_grad():
                reference[k]=lock.predict(models,x,k)
        v=audit.analyze(p,m,x,heads,reference,True)
        self.assertEqual(set(v['results']),{'A','V','E'})
        self.assertEqual(v['decisions'],dict(A=False,B=False,E=False,V=True))
        json.dumps(v,allow_nan=False)
        reference['V'][0]+=.0001
        with self.assertRaises(ValueError):
            audit.analyze(p,m,x,heads,reference,True)
