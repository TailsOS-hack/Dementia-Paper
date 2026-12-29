"""Synthetic checks for the full-resolution transfer study. No pretrained data needed."""
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from cortex.study import transfer_encoder as enc
from cortex.study import transfer_fit as heads,transfer_eval as audit
from cortex.study import transfer_report as report,transfer_challenge as checks
from cortex.study import paired_report


class FrozenNetwork(unittest.TestCase):
    def test_early_tiles_preserve_full_atlas_and_pool_alignment(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            model = enc.Encoder()
            x = torch.randn(1,1,32,64,32)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertFalse(model.training)
        with torch.no_grad():
            full = model(x,tile=0)
            for tile in (2,8,10):
                torch.testing.assert_close(full,model(x,tile=tile),atol=1e-5,rtol=1e-5)
            with self.assertRaises(ValueError):
                model(x,tile=3)
            with self.assertRaises(ValueError):
                model.train()(x)

    def test_no_implicit_download_or_unverified_source(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                enc.load(folder)
            (Path(folder)/enc.NAME).write_bytes(b'invalid')
            with self.assertRaises(ValueError):
                enc.load(folder)

    def test_end_planes_orientation_mass_and_exact_channel_integrals(self):
        shape = (100,119,110)
        labels = np.zeros(shape,'u1')
        labels[1:-1,2:-3,3:-5] = 3
        labels[1:4,5:8,4:10] = 17
        labels[-2,2,3] = 53
        labels[60:70,40:45,8:38] = 2
        mask = labels>0
        p,_,_ = enc.projector(mask,np.eye(4))
        self.assertTrue(p.axis)
        self.assertLess(p.mapping[0,2],0)
        self.assertGreater(p.mapping[1,1],0)
        self.assertGreater(p.mapping[2,0],0)
        small = np.isin(labels,[17,53])
        z = enc.reduce(small,p)
        expected = p.push(small).reshape(5,32,6,32,5,32).mean((1,3,5),dtype='d')
        np.testing.assert_allclose(z,expected,rtol=1e-5,atol=1e-12)
        self.assertTrue(z[4,0,0]>0 and z[4,0,4]>0)
        volume = np.broadcast_to(np.arange(shape[0])[:,None,None],shape).astype('f')
        r = enc.prepare(volume,labels,np.eye(4))
        np.testing.assert_allclose(r['image'].sum(dtype='d'),enc.CANVAS,rtol=1e-6)
        self.assertEqual((r['coverage']['acquired'],r['coverage']['covered']),(100,98))
        self.assertLess(r['relative_mass_error'],1e-5)
        flip = np.eye(4)
        flip[2,2] = -1.
        flip[2,3] = shape[-1]-1
        other = enc.prepare(volume[:,:,::-1],labels[:,:,::-1],flip)
        np.testing.assert_allclose(other['image'],r['image'],atol=1e-6)
        np.testing.assert_allclose(other['tissues'],r['tissues'],atol=1e-8)

    def test_oblique_transformation_encloses_all_corner_subcells(self):
        m = np.ones((72,74,83),bool)
        a = np.eye(4)
        c,s = np.cos(.15),np.sin(.15)
        a[:2,:2] = [[c,-s],[s,c]]
        p,cover,spacing = enc.projector(m,a)
        self.assertFalse(p.axis)
        self.assertEqual(cover['brain'],72)
        self.assertEqual(cover['covered'],72)
        self.assertGreater(min(spacing),.3)
        self.assertTrue(cover['margin']>7.99)
        with self.assertRaises(ValueError):
            enc.projector(~m,a)


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5321)
        self.y = np.tile([0,1],16)
        self.roles = np.repeat(np.arange(4),8)

    def test_every_inner_fit_excludes_both_folds_and_calibration_omits_outer(self):
        for k in heads.ARMS:
            n = 72 if k=='L' else 64
            x = self.rng.normal(size=(32,n))
            x[:,3] = .5
            truth = heads.train(k,x,self.y,self.roles)
            other = x.copy()
            other[:8] *= 12.
            label = self.y.copy()
            label[:8] = 1-label[:8]
            shifted = heads.train(k,other,label,self.roles)
            self.assertEqual(truth['nested']['folds']['0'],shifted['nested']['folds']['0'])
            self.assertNotEqual(truth['fits']['full'],shifted['fits']['full'])
            self.assertEqual(len(truth['fits']),11)
            for r in truth['fits'].values():
                omit = r['omitted']
                self.assertEqual(r['training'],np.flatnonzero(~np.isin(self.roles,omit)).tolist())
                if 0 in omit:
                    self.assertEqual(r,shifted['fits'][heads.key(omit)])
            model = dict(models={k:truth})
            head,cal = heads.select(model,k,0)
            self.assertAlmostEqual(heads.output(head,cal,x[0])[1],truth['nested']['probability'][0],places=13)
            self.assertEqual(head['scale'][3],1.)
            self.assertEqual(heads.select(model,k,-1)[0]['n'],32)
            with self.assertRaises(ValueError):
                heads.select(model,k,4)
            json.dumps(truth,allow_nan=False)

    def test_analytical_terminal_gradient_and_preserved_cutoff(self):
        x = self.rng.normal(size=(32,72))
        h = heads.estimate('L',x,self.y)
        cal = dict(slope=.7,offset=.2,threshold=.6)
        cube = self.rng.normal(size=(72,*enc.FINAL))
        _,score = heads.output(h,cal,cube.mean((1,2,3)))
        field,err = audit.gradient(cube,h,cal,score)
        self.assertEqual(field.shape,enc.SIZE)
        self.assertLess(max(err.values()),1e-10)
        with self.assertRaises(ValueError):
            audit.gradient(cube,h,cal,1.)
        mask = np.ones((10,10,10),bool)
        zeros = audit.support(np.zeros(mask.shape),mask,True)
        self.assertEqual(zeros['AD_decile'],0)
        self.assertIsNone(zeros['AD_outside'])
        m = audit.support(-np.arange(1000.).reshape(mask.shape),mask,False)
        self.assertEqual(m['AD_positive'],0)
        self.assertEqual(m['called_decile'],1)

    def test_collision_checks_and_signed_changes_across_stress(self):
        cuts = {a:.5 for a in audit.ARMS}
        clean,stress,age = [],[],[]
        for i,v in enumerate(self.y):
            a = {k:float(.3+.3*v) for k in audit.ARMS}
            a['K0'] = 1.-a['K0']
            clean.append(dict(i=i,scores=a,thresholds=cuts,role=0))
            for label in paired_report.LEVELS[1:]:
                stress.append(dict(origin=dict(i=i,role=0,condition=label),scores=a.copy()))
            age.append(dict(origin=dict(i=i,age=50+i),scores=a.copy(),accepted=True))
        result = report.paired(self.y,clean,stress,[.5]*32,reps=200)
        self.assertEqual(result['differences']['K_K0']['clean_balanced']['ci'],[1.,1.])
        ages = report.technical(age,cuts,reps=200)
        self.assertTrue(report.decision(result,ages)['further_testing'])
        for v in age:
            v['scores']['K']=.1
        flat = report.technical(age,cuts,reps=200)
        self.assertFalse(flat['estimable'])
        self.assertFalse(report.decision(result,flat)['further_testing'])
        del stress[0]['scores']
        failure = report.paired(self.y,clean,stress,[.5]*32,reps=200)
        self.assertLess(failure['arms']['K']['average']['balanced']['mean'],1.)
        self.assertEqual(failure['differences']['K_E']['absolute']['n'],31)
        with self.assertRaises(ValueError):
            report.paired(self.y,clean,stress+[stress[0]],[.5]*32,reps=200)
        with self.assertRaises(ValueError):
            report.technical(age+[age[0]],cuts,reps=50)
        json.dumps(result,allow_nan=False)

    def test_no_extra_score_after_native_rejection(self):
        header = dict(accepted=False,condition='test')
        r = dict(row=0,origin=header,accepted=False,failure='Prior processing failure')
        checks.valid(r,0,header)
        with self.assertRaises(ValueError):
            checks.valid({**r,'scores':{'K':.6}},0,header)
        with self.assertRaises(ValueError):
            checks.valid(r,1,header)
