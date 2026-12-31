"""Alternative reference uses individual Python rational values on artificial arrays."""
from copy import deepcopy
from fractions import Fraction
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from cortex.study import release_arithmetic as exact,release_resolution as review
from test_release_resolution import mock


def simple(x,y):
    def lift(data):
        a=[Fraction(float(v))*2**exact.SHIFT for v in data.flat]
        if not all(v.denominator==1 for v in a):
            raise AssertionError('Expected integers')
        return [v.numerator for v in a]
    x,y=lift(x),lift(y)
    def inner(a,b):
        return sum(i*j for i,j in zip(a,b,strict=True))
    return len(x),sum(x),sum(y),inner(x,x),inner(x,y),inner(y,y)


def margin(value=0.):
    rng=np.random.default_rng(19)
    x=(30+rng.normal(size=(12,11,20))).astype('f')
    y=x+rng.normal(0,.10,x.shape).astype('f')
    return tuple(np.pad(a,1,constant_values=value) for a in (x,y))


class Arithmetic(TestCase):
    def test_every_range_sign_and_subnormal(self):
        rng=np.random.default_rng(478)
        a=rng.integers(0,2**32,size=2000,dtype='uint32').view('f')
        a=a[np.isfinite(a)]
        extreme=np.array([1,-1,np.finfo('f').max,-np.finfo('f').max,0,-0.,
                          np.nextafter(np.float32(0.),np.float32(1.))],dtype='f')
        x=np.concatenate((a,extreme))
        y=rng.permutation(x)
        for u,v in ((x,y),(x,-x),(-y,x),(extreme,extreme)):
            measured=exact.moments(u,v)
            self.assertEqual(measured,simple(u,v))
            with patch.object(exact,'CHUNK',17):
                self.assertEqual(exact.moments(u,v),measured)
        self.assertTrue(exact.exceeds(exact.moments(x,-x)))

    def test_nontrivial_boundary(self):
        for cross,expected in ((999,True),(-999,True),(998,False),(1000,True)):
            self.assertEqual(expected,exact.exceeds((4,0,0,1000,cross,1000)))
        for s in ((4,0,0,0,0,0),(2,0,0,1,2,1),(10,0.,0,1,1,1)):
            with self.assertRaises(ValueError):
                exact.exceeds(s)

    def test_integer_reconstruction(self):
        for value in (0.,-7.375):
            a,b=margin(value)
            result=review.physical(mock(a),mock(b),['full'])
            self.assertTrue(result['margin']['checked'])
            self.assertLess(result['full']['distance'],.002)
            self.assertGreater(result['trimmed']['distance'],.002)
            with self.assertRaises(ValueError):
                review.physical(mock(a),mock(b),['full','trimmed'])

    def test_inequivalent_borders_and_unsupported_values(self):
        a,b=margin()
        x,y=a[1:-1,1:-1,1:-1],b[1:-1,1:-1,1:-1]
        for z in (np.pad(y,1,constant_values=-1),np.pad(y,((0,2),(1,1),(1,1))),
                  np.pad(np.flip(y),1)):
            with self.assertRaises(ValueError):
                exact.verify(a,z,x,y)
        for u,v in ((x,y.astype('d')),(x,np.full_like(y,np.nan)),(x,x[1:])):
            with self.assertRaises(ValueError):
                exact.moments(u,v)

    def test_no_omitted_measurement_or_altered_receipt(self):
        a,b=margin()
        result=review.physical(mock(a),mock(b),['full'])
        flag=dict(pair=[1,8],views=['full'])
        second=dict(passes={name:dict(exact=[dict(pair=[33,40],**result[name])])
                            for name in ('full','trimmed')})
        exact.recorded(result,flag,second)
        for field in ('trimmed','margin'):
            with self.assertRaises(ValueError):
                exact.recorded({**result,field:None},flag,second)
        for key in ('total','equal','distance','correlation'):
            change=deepcopy(second)
            change['passes']['trimmed']['exact'][0][key]+=1
            with self.assertRaises(ValueError):
                exact.recorded(result,flag,change)
        with self.assertRaises(ValueError):
            exact.recorded(result,dict(pair=[1,8],views=['full','trimmed']),second)
