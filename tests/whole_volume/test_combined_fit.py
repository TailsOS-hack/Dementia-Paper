"""Artificial outputs from five families. No access to clinical data."""
from __future__ import annotations
from copy import deepcopy
import unittest
from unittest.mock import patch
import numpy as np
from scipy.special import expit
from cortex.study import combined_fit as cf,combined_training as ct


def sample(large=False):
    rng=np.random.default_rng(7118)
    rows=[]
    raw=[]
    profiles=[]
    for code,group in enumerate(ct.CENTERS):
        totals=ct.checks.COUNTS[group] if large else (7,7)
        for y,count in enumerate(totals):
            for v in range(count):
                accepted=v!=4 or code==0
                a,b={},{}
                r=dict(i=len(rows),accepted=accepted,
                       origin=dict(y=y,age=int(rng.integers(45,93)),center=group,index=len(rows)))
                for m in ct.groups.SPLITS:
                    if m&(1<<code):
                        continue
                    z=rng.normal()+.48*(2*y-1)+.36*(code-1)
                    a[str(m)]={k:(rng.normal(z,.8,3).astype('f').tolist() if k in ct.base.nets.ARMS
                                   else [float(rng.normal(z,.9))])
                               for k in (ct.base.ALL_KINDS if accepted else ('T_all',))}
                    b[str(m)]={k:[float(rng.normal(z,.6))] for k in ct.local.head.METHODS} if accepted else {}
                rows.append(r)
                raw.append(a)
                profiles.append(b)
    return rows,raw,profiles


class Solver(unittest.TestCase):
    def setUp(self):
        g=np.random.default_rng(5198)
        self.y=np.tile([0,1],36)
        self.sites=np.repeat([1,2,4],24)
        self.x=g.normal(size=(72,5))+np.arange(5)*.28*(2*self.y[:,None]-1)
        self.x[self.sites==2,-1]*=-1

    def test_transform_and_anchor(self):
        t=cf.features(self.x)
        np.testing.assert_allclose(t,4*expit(self.x)-2,atol=1.e-12)
        m=cf.fit(self.x,self.y,self.sites,'Equal')
        v,c=cf.predict(m,self.x)
        np.testing.assert_allclose(v,t.mean(1),atol=1.e-15)
        np.testing.assert_allclose(c,.2*t)
        self.assertTrue(all(v==0. for v in cf.predict(m,np.zeros_like(self.x))[0]))
        with self.assertRaises(ValueError):
            cf.predict(dict(m,members=list(reversed(cf.MEMBERS))),self.x)

    def test_rejects_bad_labels_shapes_cells_and_modes(self):
        for x,y,g in ((self.x[:,1:],self.y,self.sites),(self.x,self.y+1,self.sites),
                       (self.x,self.y,self.sites*0),(self.x,self.y,self.sites[:-1]),
                       (self.x[:27],self.y[:27],self.sites[:27]),(self.x*np.nan,self.y,self.sites)):
            with self.assertRaises(ValueError):
                cf.fit(x,y,g,'Guarded')
        with self.assertRaises(ValueError):
            cf.fit(self.x,self.y,self.sites,'Other')

    def test_gradients(self):
        data=cf.inputs(self.x,self.y,self.sites)
        theta=np.r_[.71,.4,.2,.1,.2,.1]
        for guarded in (True,False):
            loss,grad,L,w=cf.evaluate(theta,*data,guarded)
            self.assertAlmostEqual(w.sum(),1)
            if guarded:
                self.assertEqual(np.argmax(w),np.argmax(L))
            else:
                self.assertAlmostEqual(np.ptp(w),0.)
            for j,d in enumerate(np.eye(6)*.00001):
                a,b=[cf.evaluate(theta+sign*d,*data,guarded)[0] for sign in (1,-1)]
                self.assertAlmostEqual(grad[j],(a-b)/.00002,8)
            self.assertGreater(loss,0.)

    def test_primal_bounds_cover_independent_optimum(self):
        data=cf.inputs(self.x,self.y,self.sites)
        for guarded in (True,False):
            q,_,__=cf.optimize(*data,guarded)
            alt,reference=cf.alternative(self.x,self.y,self.sites,guarded)
            np.testing.assert_allclose(q,alt,atol=1.e-5)
            for z in [q,cf.ANCHOR,np.r_[.3,0.,0.,0.,0.,1.]]:
                value,g,_,__=cf.evaluate(z,*data,guarded)
                self.assertLessEqual(value-cf.bound(z,g),reference+1.e-11)
            self.assertLess(cf.bound(q,cf.evaluate(q,*data,guarded)[1]),cf.GAP)
            self.assertAlmostEqual(reference,cf.evaluate(q,*data,guarded)[0],9)

    def test_corners_and_redundant_inputs(self):
        for mode in cf.RULES[1:]:
            for a in [np.zeros_like(self.x),self.x*1000,self.x*.0001,
                      self.x[:,:1]*np.ones((1,5)),np.column_stack([self.y]*5)]:
                x=cf.fit(a,self.y,self.sites,mode)
                self.assertLessEqual(x['gap'],cf.GAP)
                self.assertLessEqual(x['objective_error'],1.e-9)
                self.assertAlmostEqual(sum(x['weights']),1)
                self.assertGreaterEqual(min(x['weights']),0.)
                if np.all(a==0.):np.testing.assert_allclose(x['weights'],.2)

    def test_balance_is_unchanged_when_one_cell_is_repeated(self):
        ids=np.flatnonzero((self.sites==1)&(self.y==1))
        q=np.r_[np.arange(len(self.x)),np.tile(ids,5)]
        for k in cf.RULES:
            v=cf.fit(self.x,self.y,self.sites,k)
            w=cf.fit(self.x[q],self.y[q],self.sites[q],k)
            np.testing.assert_allclose(v['weights'],w['weights'],atol=1.e-6)
            self.assertAlmostEqual(v['intercept'],w['intercept'],6)

    def test_wrong_solver_reference_is_fatal(self):
        with patch.object(cf,'alternative',return_value=(np.ones(6),1.)):
            with self.assertRaises(ValueError):
                cf.fit(self.x,self.y,self.sites,'Average')

    def test_projection(self):
        for a in [np.array([2.,1.,1.,1.,1.,1.]),np.arange(6),np.arange(6)/9-7]:
            t=cf.step(a)
            cf.valid(t)
            self.assertEqual(t[0],a[0])
            np.testing.assert_allclose(t,cf.step(t))
        with self.assertRaises(ValueError):cf.valid(np.zeros(6))


class Isolation(unittest.TestCase):
    def test_excluded_records_have_no_effect_on_any_fit(self):
        original=sample()
        for mask in (3,5,6):
            rows,raw,profiles=deepcopy(original)
            prior=ct.combine(*original,mask)
            for i,row in enumerate(rows):
                if row['origin']['center'] in ct.groups.groups(mask):
                    continue
                row['origin']['y']=1-row['origin']['y']
                row['origin']['age']=991
                row['accepted']=not row['accepted']
                raw[i]={}
                profiles[i]={'invalid':None}
            self.assertEqual(ct.combine(rows,raw,profiles,mask),prior)
            self.assertTrue(all(rows[i]['origin']['center'] in ct.groups.groups(mask)
                                for i,m in prior['source']))

    def test_mask_and_source_identity(self):
        rows,a,b=sample()
        for mask in ct.base.CALIBRATE:
            x,y,g,which,source=ct.training(rows,a,b,mask)
            self.assertEqual(len(x),len(which))
            self.assertEqual(len(source),len(y))
            for valid,(i,m) in enumerate(source):
                bit=ct.groups.group_key(rows[i]['origin']['center'])
                self.assertEqual(bit|m,mask)
                self.assertFalse(bit&m)
                self.assertEqual(valid in which,rows[i]['accepted'])
        with self.assertRaises(ValueError):ct.combine(rows,a,b,1)

    def test_corrupt_inputs(self):
        for col in range(5):
            rows,a,b=sample()
            if col==0:a[0]['2'].pop('V')
            elif col==1:a[0]['2']['J']=[np.nan]
            elif col==2:b[0]['2']['Pair']=[1,2]
            elif col==3:a[0].pop('2')
            else:rows[0]['accepted']=False
            with self.assertRaises(ValueError):
                ct.combine(rows,a,b,3)

    def test_failed_scans_remain_in_calibration_denominator(self):
        rows,a,b=sample()
        full=ct.combine(rows,a,b,7)
        self.assertEqual([v['accepted'] for v in full['cells']],[7,7,6,6,6,6])
        for r in full['models'].values():
            c=r['calibration']
            self.assertEqual((c['n'],c['available'],c['ad'],c['positive_available']),(42,38,21,19))

    def test_all_usable_fits_repeat_and_only_use_training_outputs(self):
        rows,a,b=sample()
        cuts=ct.base.compute(rows,a)
        result=ct.fit_all(rows,(dict(calibrations=cuts),a),b)
        self.assertEqual(set(result),{'3','5','6','7'})
        self.assertEqual(ct.fit_all(rows,(dict(calibrations=cuts),a),b),result)
        cuts['5']['mask']=3
        with self.assertRaises(ValueError):ct.fit_all(rows,(dict(calibrations=cuts),a),b)
