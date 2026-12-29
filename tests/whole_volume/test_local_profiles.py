"""Development-free mathematical checks for the WHV-L3 whole-volume representation."""
from __future__ import annotations

from itertools import permutations,product
import unittest

import numpy as np

from cortex.study import center_sampling as design,local_profiles as local


def artificial(seed=127,shape=(6,9,7)):
    rng=np.random.default_rng(seed)
    mask=rng.random(shape)>.21
    occ=rng.uniform(.025,1.23,shape)*mask
    parts=rng.dirichlet(np.arange(1,10),size=shape).transpose(3,0,1,2)[:8]
    return np.stack([occ*rng.uniform(-.2,1.35,shape),occ,*(parts*occ)]).astype('f')


def independent(x):
    """Sparse direct radial distances and population moments, no convolution API."""
    a=x.astype(float)[:,x[1]>0.]
    I=a[0]/a[1]
    idx=np.column_stack(np.nonzero(x[1]>0.))
    d=np.abs(idx[:,None,:]-idx[None,:,:])
    hip=a[5]
    medial=hip+a[7]
    weights=[r/r.sum() for r in (a[1],medial,a[2],a[3])]
    volume=a[1].sum()
    terms=[-(hip.sum()/volume),-a[7].sum()/volume,-a[2].sum()/volume,
           a[4].sum()/volume,a[6].sum()/max(1.e-6*volume,a[6].sum()+hip.sum())]
    shape,signal=[],[]
    for sigma in [1.5,4.]:
        radial=np.exp(-.5*np.sum(d**2,axis=2)/sigma**2)
        radial[d.max(axis=2)>4*sigma]=0.
        kernel=radial*a[1][None,:]
        kernel/=kernel.sum(1,keepdims=True)
        mean=(kernel*I[None,:]).sum(1)
        variance=(kernel*(I[None,:]-mean[:,None])**2).sum(1)
        for r in (a[4]+a[6]+a[8],a[2],a[3],medial):
            q=(kernel*(r/a[1])[None,:]).sum(1)
            shape.extend(float((w*q).sum()) for w in weights)
        for q in (mean,variance,(I-mean)**2):
            signal.extend(float((w*q).sum()) for w in weights)
    return np.array(terms+shape+signal)


def model(x):
    r=np.random.default_rng(173)
    mean=x+r.normal(size=len(x))*.08
    mean[::7]=x[::7]
    b=r.normal(size=len(x)+1)
    b[:5]=np.abs(b[:5])
    return dict(kind='Pair',mean=mean.tolist(),
                spread=r.uniform(.0001,.4,len(x)).tolist(),coef=b.tolist())


class VolumeTests(unittest.TestCase):
    def test_direct_calculation(self):
        v=artificial()
        x=local.profile(v)
        self.assertEqual(len(x),61)
        self.assertEqual(len(set(local.FEATURES)),61)
        np.testing.assert_allclose(x,independent(v),atol=1.e-13,rtol=0.)
        # Large values are intentional on a conservative oblique integration grid.
        self.assertGreater(float(v[1].max()),1.)
        s=v.astype('d').sum((1,2,3))
        ratios=design.shape_terms([s[2:]/s[1]])[0]
        np.testing.assert_allclose(x[:5],ratios,atol=1.e-13,rtol=0.)

    def test_all_axis_conventions(self):
        v=artificial()
        x=local.profile(v)
        checks=0
        for order in permutations((1,2,3)):
            for flip in product((1,-1),repeat=3):
                other=v.transpose(0,*order)[:,::flip[0],::flip[1],::flip[2]]
                np.testing.assert_allclose(local.profile(other),x,rtol=0.,atol=1.e-13)
                checks+=1
        self.assertEqual(checks,48)

    def test_boundary_and_shift(self):
        v=artificial()
        x=local.profile(v)
        out=np.pad(v,((0,0),(4,0),(0,5),(1,4)))
        np.testing.assert_allclose(local.profile(out),x,rtol=0.,atol=1.e-13)
        np.testing.assert_allclose(local.profile(out*2.),x,rtol=0.,atol=1.e-13)
        v[0]=v[1]*.5
        z=local.profile(v)[37:].reshape(2,3,4)
        np.testing.assert_allclose(z[:,0],.5,atol=1.e-13)
        np.testing.assert_allclose(z[:,1:],0.,atol=1.e-13)

    def test_bad_inputs(self):
        v=artificial()
        for a in (v[1:],v[0],v[:,:1],v.astype('u1'),np.zeros_like(v)):
            with self.assertRaises(ValueError):
                local.profile(a)
        for k,val in ((0,np.nan),(0,1.),(1,0.),(3,0.),(2,-.1),(5,0.),(7,2.)):
            a=v.copy()
            a[k]=val
            with self.assertRaises(ValueError):
                local.profile(a)

    def test_decompositions(self):
        v=artificial()
        x=local.profile(v)
        params=model(x)
        a,b,r=local.maps(v,x,params)
        baseline=params['coef'][-1]
        for s in (a.sum(),b.sum(),sum(r['blocks']),sum(r['terms'])):
            self.assertAlmostEqual(s+baseline,local.logits(x,params),places=10)
        self.assertGreater(float(np.abs(a-b).sum()),.01)
        self.assertEqual(np.count_nonzero(a[v[1]==0.]),0)
        self.assertEqual(np.count_nonzero(b[v[1]==0.]),0)
        # Different participant profiles cannot be mixed silently.
        with self.assertRaises(ValueError):
            local.maps(artificial(2),x,params)
        with self.assertRaises(ValueError):
            local.maps(v,x,dict(params,kind='Shape'))
        bad={**params,'coef':[-1.]+params['coef'][1:]}
        with self.assertRaises(ValueError):
            local.logits(x,bad)

    def test_identical_mean_and_sparse_horn(self):
        v=artificial().astype('d')
        v[5:7]*=1.e-10
        x=local.profile(v)
        np.testing.assert_allclose(x,independent(v),atol=1.e-12,rtol=0.)
        params=model(x)
        params['mean']=x.tolist()
        a,b,r=local.maps(v,x,params)
        self.assertAlmostEqual(a.sum(),0.,places=10)
        self.assertAlmostEqual(b.sum(),0.,places=10)
        self.assertGreater(np.abs(a).sum(),.01)
        self.assertEqual(r['raw'],r['intercept'])
        self.assertEqual(local.multiplier(.1,.1,.25,-2.),-8.)
