"""Known answers for the constrained readout on artificial groups."""
import math
import unittest

import numpy as np

from cortex.study import center_sampling as scheme,transformer_head as head


def arrays(n=48,width=12,seed=6381):
    rng=np.random.default_rng(seed)
    y=np.arange(n)%2
    centers=np.array([scheme.GROUPS[(i//2)%3] for i in range(n)])
    years=rng.uniform(45,90,n)
    w=scheme.weight(y,centers,years,True)
    t=rng.normal(size=(n,4,width))
    f=rng.normal(size=(n,5))
    t[:,1]+=np.linspace(-1.,1.,n)[:,None]
    f[:,0]+=y*1.5
    f[:,1]-=y*1.5
    return t,f,y,centers,w


class ReadoutTests(unittest.TestCase):
    def test_inputs_and_exact_penalty(self):
        t,f,*_=arrays()
        np.testing.assert_array_equal(head.basis(t,f,'Stable'),
                                      np.column_stack((f,t[:,1],t[:,2])))
        np.testing.assert_array_equal(head.basis(t,f,'Random'),t[:,3])
        np.testing.assert_array_equal(head.basis(t,f,'First'),t[:,0])
        self.assertEqual(head.layout('First',768)[0],0)
        self.assertEqual(head.layout('Joint',768)[0],5)
        np.testing.assert_array_equal(head.layout('Joint',768)[1],
                                      np.r_[np.full(5,2.5),np.full(1536,768.),.01])
        np.testing.assert_array_equal(head.layout('Terms',768)[1],np.r_[np.full(5,2.5),.01])
        np.testing.assert_array_equal(head.layout('Mean',768)[1],np.r_[np.full(768,384.),.01])

    def test_floors_and_intercept(self):
        a=np.ones((10,12))
        a[:,5]=np.arange(10)*1.e-10
        p=head.scale(a,5)
        self.assertEqual(p['spread'],[.0001]*5+[1.]*7)
        u=head.design(a,p)
        np.testing.assert_array_equal(u[:,0],0.)
        np.testing.assert_array_equal(u[:,-1],1.)
        extreme=head.design(a*1.e9,p)
        self.assertLessEqual(np.max(abs(extreme)),2.)

    def test_between_center_penalty_in_logit_units(self):
        t,f,y,c,w=arrays()
        x=head.design(f,head.scale(f,5))
        b=np.arange(6)/4.
        raw=head.product(x,b)
        A=head.differences(x,y,w,c,True)
        direct=[]
        for label in (0,1):
            v=[]
            for group in scheme.GROUPS:
                keep=(y==label)&(c==group)
                v.append(np.average(raw[keep],weights=w[keep]))
            direct.extend([(v[0]-v[1])**2,(v[0]-v[2])**2,(v[1]-v[2])**2])
        self.assertAlmostEqual(.5*sum(head.product(A,b)**2),len(y)*np.mean(direct)/8,places=13)
        self.assertEqual(A.shape,(6,6))
        self.assertFalse(A[:,-1].any())
        self.assertFalse(head.differences(x,y,w,c,False).size)

    def test_gradient_and_objective(self):
        t,f,y,c,w=arrays()
        x=head.design(f,head.scale(f,5))
        a=head.differences(x,y,w,c,True)
        b=np.arange(6)/6.
        penalty=head.layout('Terms',12)[1]
        value,g=head.objective(b,x,y,w,penalty,a)
        z=head.product(x,b)
        expected=sum(wi*math.log1p(math.exp((1-2*yi)*zi))
                     for yi,wi,zi in zip(y,w,z,strict=True))
        expected+=.5*(sum(penalty*b*b)+sum(head.product(a,b)**2))
        self.assertAlmostEqual(value,expected,places=12)
        for i in range(len(g)):
            step=np.zeros_like(b)
            step[i]=1.e-5
            plus,minus=[head.objective(b+d,x,y,w,penalty,a)[0] for d in (step,-step)]
            self.assertAlmostEqual((plus-minus)/2.e-5,g[i],places=7)

    def test_all_models_reach_a_checked_optimum(self):
        t,f,y,c,w=arrays()
        for method in head.ARMS:
            model=head.train(t,f,method,y,c,w)
            self.assertLess(model['gap'],1.e-8)
            self.assertLess(model['gradient'],1.e-4)
            self.assertEqual(len(head.score(t,f,model)),len(t))
            if method in head.CONSTRAINED:
                self.assertGreaterEqual(min(model['coef'][:5]),0.)
                self.assertEqual(model['coef'][1],0.)

    def test_independent_terms_fit_agrees(self):
        t,f,y,c,w=arrays()
        original=scheme.fit(f,y,w,'J')
        alternative=head.train(t,f,'Terms',y,c,w)
        np.testing.assert_allclose(original['coef'],alternative['coef'],atol=1.e-6,rtol=0.)
        np.testing.assert_allclose(scheme.logits(f,original),head.score(t,f,alternative),
                                   atol=1.e-6,rtol=0.)
        self.assertAlmostEqual(original['objective'],alternative['loss'],places=10)

    def test_single_center_is_identical(self):
        t,f,y,c,w=arrays()
        c[:]=c[0]
        a,b=[head.train(t,f,kind,y,c,w) for kind in ('Joint','Stable')]
        self.assertEqual(a['coef'],b['coef'])
        self.assertEqual(a['loss'],b['loss'])

    def test_gap_bounds_suboptimal_point(self):
        t,f,y,c,w=arrays()
        model=head.train(t,f,'Terms',y,c,w)
        b=np.r_[np.full(5,.25),-.2]
        x=head.design(f,model)
        p=head.layout('Terms',12)[1]
        a=head.differences(x,y,w,c,False)
        grad,gap=head.certificate(b,x,y,w,p,a,5)
        self.assertGreater(grad,.1)
        self.assertGreaterEqual(gap,head.objective(b,x,y,w,p,a)[0]-model['loss'])
        with self.assertRaises(ValueError):
            head.certificate(-b,x,y,w,p,a,5)

    def test_disallowed_features_and_wrong_shape(self):
        t,f,y,c,w=arrays()
        good=head.train(t,f,'Stable',y,c,w)
        with self.assertRaises(ValueError):
            head.score(t,f,dict(good,coef=[-1.]+good['coef'][1:]))
        with self.assertRaises(ValueError):
            head.score(t[:,:,:-1],f,good)
        with self.assertRaises(ValueError):
            head.train(t,f,'metadata',y,c,w)
        with self.assertRaises(ValueError):
            head.train(t,f,'Stable',y,c,-w)
        with self.assertRaises(ValueError):
            head.train(t,f,'First',y,np.where(y==0,'A','B'),w)
