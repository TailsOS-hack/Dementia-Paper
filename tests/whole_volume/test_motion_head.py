"""Synthetic full-stack, gradient, optimization, separation and integrity checks."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cortex.study import motion_head as h, motion_fit as train, structure


def data():
    rng=np.random.default_rng(3331)
    y=np.tile([0,0,1,1,1,0,1,1],4)
    folds=np.repeat(np.arange(4),8)
    signal=rng.normal(size=(32,5))+.55*y[:,None]
    x=signal[:,None]+rng.normal(0,.28,size=(32,5,5))
    x[:,4,0]+=.9
    x[:3,3]=np.nan
    return x,y,folds


def synthetic_lock():
    x,y,folds=data()
    return dict(roles=folds.tolist(),models={a:train.fit_arm(x,y,folds,a) for a in h.ARMS})


class RobustReadout(unittest.TestCase):
    def test_every_plane_enters_whole_volume_measurement(self):
        v=np.zeros((10,64,64,64),'f')
        v[1]=1.
        first=h.terms(v)
        for k in range(64):
            v[5,k,0,0]=1
            after=h.terms(v)
            self.assertLess(after[0],first[0])
            self.assertAlmostEqual(after[0]-first[0],-1./64**3)
            first=after
        v[3]=.2
        v[7]=.09
        v[6]=.001
        ratios=v[2:].sum((1,2,3),dtype='d')/v[1].sum(dtype='d')
        reference=structure.measurements(torch.from_numpy(ratios[None]))[0].numpy()
        np.testing.assert_allclose(h.terms(v),reference,atol=1e-14)
        with self.assertRaises(ValueError):
            h.terms(v[:9])
        v[1]=0
        with self.assertRaises(ValueError):
            h.terms(v)

    def test_all_gradients_against_symmetric_differences(self):
        x,y,_=data()
        theta=np.linspace(-.6,1.,6)
        for a in h.ARMS:
            z,valid,_,_=h.design(x,y,a)
            args=h.prepare(z,valid,y,a)
            def f(t):
                return h.objective(t,*args)[0]
            d=1.e-5
            expected=[(f(theta+d*i)-f(theta-d*i))/(2*d) for i in np.eye(6)]
            np.testing.assert_allclose(h.objective(theta,*args)[1],expected,atol=1.e-8,rtol=0)
            self.assertAlmostEqual(f(np.zeros(6)),len(x)*np.log(2))
            pred=args[0][:,1:]
            self.assertEqual(pred.shape[0],32 if a=='P' else 157)

    def test_weighting_is_per_person_per_class(self):
        x,y,_=data()
        x[10,1:]=np.nan
        for name in h.ARMS:
            z,valid,_,_=h.design(x,y,name)
            rows,target,wt,delta,coeff=h.prepare(z,valid,y,name)
            for k in range(2):
                self.assertAlmostEqual(wt[target==k].sum(),16)
            for i in range(len(x)):
                self.assertAlmostEqual(wt[np.where(valid)[0]==i].sum(),16/(y==y[i]).sum())
            self.assertAlmostEqual(coeff.sum(),31. if name=='R' else 0.)
            self.assertEqual(len(delta),len(rows)-32)

    def test_variant_omission_clean_control_and_degenerate_values(self):
        x,y,_=data()
        baseline=h.train(x,y,'P')
        x[:,1:]*=20.
        self.assertEqual(h.train(x,y,'P'),baseline)
        x[:,1:]=np.nan
        for a in ('Q','R'):
            self.assertEqual(dict(h.train(x,y,a),arm='P'),baseline)
        with self.assertRaises(ValueError):
            h.train(x,np.zeros_like(y),'Q')
        x[0,2,0]=0.
        with self.assertRaises(ValueError):
            h.train(x,y,'R')
        x[:,0,1]=np.nan
        with self.assertRaises(ValueError):
            h.train(x,y,'Q')

    def test_training_excludes_entire_person_and_all_variants(self):
        x,y,roles=data()
        for pair in ((1,),(0,3)):
            excluded=np.isin(roles,pair)
            for a in h.ARMS:
                before=train.omitted(x,y,roles,pair,a)
                changed=x.copy()
                change_y=y.copy()
                changed[excluded]=np.inf
                change_y[excluded]=999
                self.assertEqual(train.omitted(changed,change_y,roles,pair,a),before)

    def test_independent_optimum_and_consistency_tradeoff(self):
        x,y,_=data()
        views={}
        for a in ('Q','R'):
            model=h.train(x,y,a)
            self.assertLess(model['residual'],1e-6)
            self.assertLess(model['coefficient_error'],1e-6)
            self.assertTrue(np.all(np.asarray(model['coefficients'])>=0))
            z,valid,_,_=h.design(x,y,a)
            _,_,_,delta,weights=h.prepare(z,valid,y,'R')
            views[a]=np.sum(weights*np.einsum('ij,j->i',delta,model['coefficients'])**2)
        self.assertLess(views['R'],views['Q'])

    def test_nested_scores_and_boundary_tampering(self):
        x,_,folds=data()
        lock=synthetic_lock()
        train.check(lock)
        for a,model in lock['models'].items():
            target=model['nested']
            for k in range(4):
                ids=folds==k
                p,q,t,parts=train.decision(model,k,x[ids,0])
                np.testing.assert_array_equal(q,np.asarray(target['probability'])[ids])
                self.assertTrue(np.all(t==np.asarray(target['thresholds'])[ids]))
                np.testing.assert_allclose(parts.sum(1)+model['fits']['omit'+str(k)]['intercept'],p)
        for field in ['threshold','fit','outer','gradient']:
            edited=copy.deepcopy(lock)
            m=edited['models']['Q']
            if field=='threshold':
                m['nested']['thresholds'][0]+=.001
            elif field=='fit':
                del m['fits']['omit03']
            elif field=='outer':
                m['outer'][0]+=1.
            else:
                m['fits']['final']['residual']=.001
            with self.assertRaises(ValueError):
                train.check(edited)

    def test_invalid_training_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sample.npz'
            self.assertTrue(np.isnan(train.view_terms(path,dict(accepted=False,failure='empty'))).all())
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                train.view_terms(path,dict(accepted=False,failure='invalid'))
            with self.assertRaises(ValueError):
                train.view_terms(path,dict(accepted=True,archive='wrong'))
