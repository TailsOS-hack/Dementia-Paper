"""Small asymmetric volumes with known derivative or local perturbation."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
import torch

from cortex import geometry, inference, sensitivity
from cortex.study import plane_response as probe


class Readout(torch.nn.Module):
    arm='E'

    def __init__(self,weight,bias):
        super().__init__()
        self.weight=torch.nn.Parameter(torch.tensor(weight,dtype=torch.float32))
        self.register_buffer('bias',torch.tensor(float(bias)))

    def forward(self,x):
        return (x[:,0]*self.weight).sum((1,2,3))+self.bias


def example(shift=0.,tiny=False):
    x=np.zeros((10,6,6,6),dtype='f')
    x[1,1:5,2:5,1:4]=1
    x[0]=x[1]*.3
    models=[]
    for scale in (1.,2.,3.):
        w=np.zeros_like(x[0])
        w[2:4,2:5,1:4]=np.arange(-4,5).reshape(3,3)*scale/10.
        if tiny:
            w[1,3,2]=1.e-13
        models.append(Readout(w,shift))
    network=inference.Ensemble('E',models,dict(slope=.75,offset=-.2,threshold=.5))
    y=probe.tensors(models,network._input(x),network.slope,network.offset)
    return network,x,dict(raw=y[0].item(),p=y[1].item())


class ResponseTests(TestCase):
    def test_zero_vs_floor_and_deterministic_matching(self):
        pixels=np.array([0,4,4,2,4,4,0])
        masses=np.array([0,1,0,probe.FLOOR,1.e-17,1,0])
        self.assertEqual(probe.class_counts(pixels,masses),dict(zero=1,active=2,weak=2))
        self.assertEqual(probe.matched(pixels,masses),[(2,1),(3,1),(4,5)])
        self.assertTrue(all(j is None for _,j in probe.matched(pixels,masses*0)))
        with self.assertRaises(ValueError):probe.class_counts(pixels,np.ones(7))
        with self.assertRaises(ValueError):probe.class_counts(pixels,-masses)
        with self.assertRaises(ValueError):probe.class_counts(pixels*0,masses*0)
        with self.assertRaises(ValueError):probe.class_counts(pixels,np.full(7,np.nan))
        with self.assertRaises(ValueError):probe.compare(np.zeros(3),np.ones(3))
        with self.assertRaises(ValueError):probe.compare([1,1],1)

    def test_calibration_and_signal_path(self):
        net,x,baseline=example(tiny=True)
        image=deepcopy(x)
        d,g,factor,check=probe.gradients(net,x,baseline)
        self.assertLessEqual(check['maximum'],1.e-7)
        p=geometry.Projector(x[0].shape,np.eye(4),np.eye(4),x[0].shape)
        mask=x[1].astype(bool)
        previous=sensitivity.profile(p,d,mask,x[1])
        result,pairs,pixels,ad,ag=probe.profiles(p,mask,d,g,factor,previous)
        self.assertEqual(result['raw'],dict(zero=1,weak=1,active=2))
        self.assertEqual(result['score'],result['raw'])
        self.assertEqual(pairs,[(1,2),(4,3)])
        self.assertEqual(pixels.tolist(),[0,9,9,9,9,0])
        self.assertGreater(ad[1],0)
        self.assertEqual(ad[4],0)
        with self.assertRaises(ValueError):probe.gradients(net,x,dict(baseline,p=0.))
        with self.assertRaises(ValueError):probe.profiles(p,mask,d,g,factor,dict(previous,active=1))
        for i in range(1,5):
            plane,a=probe.perturbation(p,mask,i,g,ag[i])
            np.testing.assert_array_equal(plane[i],np.where(mask[i],np.where(g[i]<0,-1.,1.),0.))
            self.assertEqual(np.abs(plane).sum(),9.)
            self.assertAlmostEqual(a['projection'],ag[i])
            response=probe.symmetric(net,x,plane,g,baseline)
            self.assertLess(response['double']['raw']['error'],1.e-7)
            self.assertEqual(response['double']['raw']['tied'],i==4)
        self.assertTrue(all(m.weight.dtype==torch.float32 for m in net.models))
        np.testing.assert_array_equal(x,image)

    def test_saturated_sigmoid_is_distinct_from_zero_logit_derivative(self):
        net,x,baseline=example(60.)
        d,g,factor,_=probe.gradients(net,x,baseline)
        self.assertEqual(baseline['p'],1.)
        self.assertEqual(factor,0)
        self.assertFalse(d.any())
        self.assertTrue(g.any())

    def test_irregular_shapes_and_orientations(self):
        rng=np.random.default_rng(91)
        mask=rng.random((6,7,5))>.33
        target=(16,13,17)
        g=rng.normal(size=target).astype('f')
        for rotation in (np.eye(3),np.array([[0.,0.,1.],[-1.,0.,0.],[0.,1.,0.]]),
                         np.array([[.8,-.6,0],[.6,.8,0],[0,0,1]])):
            a=np.eye(4)
            a[:3,:3]=rotation @ np.diag([.83,.91,.94])
            a[:3,3]=np.array(target)*.5-a[:3,:3] @ np.array(mask.shape)*.5
            p=geometry.Projector(mask.shape,a,np.eye(4),target)
            method=sensitivity.orthogonal if p.axis else sensitivity.oblique
            signed,absolute=method(p,g,mask)
            for i in range(len(mask)):
                with self.subTest(axis=p.axis,frame=i):
                    v=probe.source_plane(p,mask,i,g)
                    np.testing.assert_allclose(v.sum(),signed[i],atol=3.e-6)
                    np.testing.assert_allclose(np.abs(v).sum(),absolute[i],atol=3.e-6)
                    delta,record=probe.perturbation(p,mask,i,g,absolute[i])
                    self.assertLess(record['volume_error'],1.e-5)
                    self.assertAlmostEqual(record['projection'],absolute[i],places=5)
                    with self.assertRaises(ValueError):
                        probe.perturbation(p,mask,i,g,absolute[i]+1.)
            with self.assertRaises(ValueError):probe.source_plane(p,mask,-1,g)

    def test_group_reports_retain_missing_and_repeated_comparisons(self):
        from cortex.study import weak_planes as study
        import json
        net,x,base=example(tiny=True)
        mask=x[1].astype(bool)
        d,_,_,_=probe.gradients(net,x,base)
        p=geometry.Projector(mask.shape,np.eye(4),np.eye(4),mask.shape)
        prior=sensitivity.profile(p,d,mask,x[1])
        result=study.analyze(net,x,p,mask,base,prior)
        self.assertEqual(result['comparison'],[[1,2],[4,3]])
        summary=study.summarize([result,result,None])
        self.assertEqual(summary['records'],3)
        self.assertEqual(summary['missing'],1)
        self.assertEqual(summary['affected'],2)
        self.assertEqual(summary['distinct'],4)
        self.assertEqual(summary['tissue'],8)
        self.assertEqual(summary['target']['end'],4)
        self.assertEqual(summary['matched']['end'],0)
        self.assertEqual(summary['score'],dict(active=4,weak=2,zero=2))
        self.assertEqual(study.summarize([json.loads(json.dumps(result)),result,None]),summary)
        copy=deepcopy(result)
        copy['profile']['score']['active']+=1
        with self.assertRaises(ValueError):study.summarize([copy])
        with self.assertRaises(ValueError):study.summarize([None])
        net,x,base=example(60.)
        prior=dict(total=0.,active=0)
        z=study.analyze(net,x,p,mask,base,prior)
        report=study.summarize([z])
        self.assertEqual(report['distinct'],0)
        self.assertEqual(report['absent'],4)
        self.assertIsNone(report['matched'])
        self.assertEqual(report['target']['precision']['working']['p']['tied'],4)

    def test_direction_rebuilt_on_non_cubic_fields(self):
        from cortex.study.weak_verify import active_direction
        rng=np.random.default_rng(211)
        mask=rng.random((11,6,7))>.4
        grad=rng.standard_normal((21,18,14)).astype('f')
        for rot in (np.eye(3),np.array([[0.,0.,-1.],[1.,0.,0.],[0.,1.,0.]]),
                    np.array([[.8,0,-.6],[0,1,0],[.6,0,.8]])):
            a=np.eye(4)
            a[:3,:3]=rot @ np.diag([.81,1.19,.95])
            a[:3,3]=np.array(grad.shape)/2-a[:3,:3] @ np.array(mask.shape)/2
            p=geometry.Projector(mask.shape,a,np.eye(4),grad.shape)
            for i in range(len(mask)):
                with self.subTest(frame=i):
                    expected,total,error=active_direction(p,mask,i,grad)
                    actual,counts=probe.perturbation(p,mask,i,grad,total)
                    self.assertEqual(error,counts['volume_error'])
                    np.testing.assert_array_equal(expected,actual)

    def test_second_calculation_on_real_architecture_and_artificial_data(self):
        from types import SimpleNamespace
        from cortex import networks
        from cortex.study import weak_planes as study,weak_verify as check
        prior=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,prior)
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(423)
            members=[networks.Spatial('E').eval() for _ in range(3)]
        config=dict(slope=1.,offset=45.,threshold=.5)
        network=inference.Ensemble('E',members,config)
        x=np.random.default_rng(81).uniform(.01,1,size=(10,8,8,8)).astype('f')
        mask=np.zeros((8,8,8),bool)
        mask[2:4,1:6,2:5]=1
        x*=mask
        x[1]=mask
        p=geometry.Projector(mask.shape,np.eye(4),np.eye(4),mask.shape)
        inp=network._input(x)
        reference=probe.tensors(members,inp,1.,45.)
        state=[m.state_dict() for m in members]
        for expected,actual in zip(reference,check.forward(inp,state,1.,45.),strict=True):
            self.assertTrue(torch.equal(expected,actual))
        z=dict(raw=reference[0].item(),p=reference[1].item())
        old=dict(active=0,total=0.)
        prior=dict(results=dict(E=[old]),axes=[dict(acquired=8,brain=2)])
        record=study.analyze(network,x,p,mask,z,old)
        self.assertEqual(check.matches(record,prior),2)
        # An adjacent floating-point value can result from reassociation.
        rounded=deepcopy(record)
        prob,slope=.23,.7
        self.assertNotEqual(slope*prob*(1-prob),prob*(1-prob)*slope)
        rounded.update(score=prob,slope=slope,factor=prob*(1-prob)*slope)
        rounded['planes']['logit']=[0.]*8
        rounded['profile']['raw']=dict(active=0,zero=2,weak=0)
        for item in rounded['fields'].values():
            item['d_logit']=0.
        self.assertEqual(check.matches(rounded,prior),2)
        rounded['factor']=slope*prob*(1-prob)
        with self.assertRaises(ValueError):check.matches(rounded,prior)
        classifier=SimpleNamespace(models=members,params=config)
        check.replay(record['fields'].values(),classifier,record,p,mask,x)
        fields=list(record['fields'].values())
        self.assertEqual(check.statistics(fields),study.describe(fields))
        changed=deepcopy(record)
        changed['comparison'][0][1]=1
        with self.assertRaises(ValueError):check.matches(changed,prior)
        changed=deepcopy(record)
        changed['planes']['pixels'][2]=0
        with self.assertRaises(ValueError):check.matches(changed,prior)
        bad=deepcopy(fields[0])
        bad['differences']['double']['p']['peak']=1
        with self.assertRaises(ValueError):check.replay([bad],classifier,record,p,mask,x)
