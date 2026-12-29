"""Optimization, directionality and excluded-group isolation in WHV-L5."""
from copy import deepcopy
from math import log
import unittest

import numpy as np
from scipy.optimize import check_grad

from cortex.study import grid_head as head


def synthetic(seed=710):
    rng=np.random.default_rng(seed)
    n=42
    y=np.arange(n)%2
    a=rng.normal(size=(n,head.WIDTH))+.35*y[:,None]
    x=np.stack([a,a+.28*rng.normal(size=a.shape)],axis=1)
    w=rng.random(n)+.5
    rows=[dict(i=i,accepted=True,origin=dict(center=head.groups.GROUPS[i//14],
          y=int(y[i]),index=i%14,age=50.+i%31)) for i in range(n)]
    return rng,rows,x,y,w


class Optimization(unittest.TestCase):
    def test_smooth_bounds(self):
        rng=np.random.default_rng(621)
        values=rng.uniform(0.,900.,(130,2))
        values[:33,0]=values[:33,1]
        cost,slope=head.risk(values,True)
        np.testing.assert_allclose(cost[:33],values[:33,0],atol=1.e-11)
        np.testing.assert_array_equal(slope[:33],np.full((33,2),.5))
        self.assertTrue(np.all(cost>=values.max(1)-log(2)/8-1.e-12))
        self.assertTrue(np.all(cost<=values.max(1)+1.e-12))
        self.assertTrue((slope>=0).all())
        np.testing.assert_allclose(slope.sum(1),1.)
        np.testing.assert_array_equal(head.risk(values,False)[0],values[:,0])
        np.testing.assert_allclose(head.risk(values[:,::-1],True)[0],cost)
        np.testing.assert_allclose(head.risk(values[:,::-1],True)[1],slope[:,::-1],atol=1.e-14)

    def test_derivatives(self):
        rng,_,x,y,w=synthetic()
        penalty=rng.uniform(.1,8.,head.WIDTH)
        for paired in (False,True):
            for scale in (.1,1.,12.,120.):
                b=rng.normal(size=head.WIDTH)*scale
                params=x,y,w,penalty,paired
                value,g=head.cost(b,*params)
                alt,other=head.direct(b,*params)
                self.assertAlmostEqual(value,alt,8)
                np.testing.assert_allclose(g,other,atol=1.e-10)
                if scale<=1.:
                    err=check_grad(lambda v:head.cost(v,*params)[0],
                                   lambda v:head.cost(v,*params)[1],b,epsilon=2.e-7)
                    self.assertLess(err,3.e-5)

    def test_ignored_display(self):
        _,_,x,y,w=synthetic()
        v=x.copy()
        v[:,1]=23.
        for k in ('Volume','Form'):
            self.assertEqual(head.solve(x,y,w,k),head.solve(v,y,w,k))
        a=head.solve(x,y,w,'Guard')
        b=head.solve(v,y,w,'Guard')
        self.assertEqual(a['mean'],b['mean'])
        self.assertEqual(a['spread'],b['spread'])
        self.assertNotEqual(a['coef'],b['coef'])

    def test_equivalent_grids(self):
        _,_,x,y,w=synthetic()
        x[:,1]=x[:,0]
        a=head.solve(x,y,w,'Form')
        b=head.solve(x,y,w,'Guard')
        np.testing.assert_allclose(a['coef'],b['coef'],atol=1.e-6)
        self.assertAlmostEqual(a['objective'],b['objective'],9)

    def test_stability_tradeoff(self):
        # An artificial feature predicts opposite labels in the two representations.
        _,_,x,y,w=synthetic()
        x.fill(0.)
        x[:,0,-1]=2*y-1
        x[:,1,-1]=-x[:,0,-1]
        a=head.solve(x,y,w,'Form')
        b=head.solve(x,y,w,'Guard')
        self.assertGreater(a['coef'][-2],.5)
        self.assertAlmostEqual(b['coef'][-2],0.,7)
        self.assertTrue((np.asarray(b['spread'])[:-1]==.0001).all())
        z=x.copy()
        z[:,1]=z[:,0]
        c=head.solve(z,y,w,'Guard')
        self.assertGreater(c['coef'][-2],.5)

    def test_fit_exclusion(self):
        _,rows,x,_,_=synthetic()
        for mask in head.groups.SPLITS:
            model=head.fit(rows,x,mask)
            for k,v in model['models'].items():
                self.assertEqual(k,v['kind'])
                self.assertTrue((np.asarray(v['coef'])[:5]>=0).all())
                self.assertLess(v['gap'],1.e-8)
                self.assertLess(v['projected'],.0001)
                self.assertLess(v['error'],1.e-8)
            if mask!=head.groups.ALL:
                changed=deepcopy(rows)
                z=x.copy()
                for i,row in enumerate(changed):
                    if i not in model['indices']:
                        row['origin'].update(age=95,y=1-row['origin']['y'])
                        z[i]+=15.
                self.assertEqual(model,head.fit(changed,z,mask))
            preds=head.predict(x,model)
            for k,z in preds.items():
                self.assertEqual(z.shape,(len(x),2))
                np.testing.assert_allclose(z[:,::-1],head.predict(x[:,::-1],model)[k],atol=1.e-13)

    def test_input_checks(self):
        _,_,x,y,w=synthetic()
        for invalid in (x[1:],x[:,:1,:],x[:,:,:-1],np.full_like(x,np.nan)):
            with self.assertRaises(ValueError):
                head.solve(invalid,y,w,'Form')
        with self.assertRaises(ValueError):
            head.solve(x,y,-w,'Guard')
        with self.assertRaises(ValueError):
            head.solve(x,y,w,'Other')
