"""Independent copy search on artificial numerical arrays."""
from copy import deepcopy
from itertools import combinations
from unittest import TestCase

import numpy as np

from cortex.study import release_projection as second, center_copies as first


def samples():
    rng = np.random.default_rng(17)
    a = rng.normal(size=(22,24,27)).astype('f')
    b = np.pad(a, ((2,1),(0,0),(1,4)))
    return [a, a.copy(), 1.3*a+5, -a, a+.03*rng.normal(size=a.shape), b,
            rng.normal(size=a.shape), rng.normal(size=b.shape), rng.normal(size=(3,4,7))]


class Projection(TestCase):
    def test_bounds(self):
        for dtype in ('f','d'):
            for shape in ((4,6,7),(14,21,33),(60,82,35)):
                rng = np.random.default_rng(sum(shape))
                x = rng.normal(size=shape).astype(dtype)
                for sign in (-1,0,1):
                    y = (sign*x + .07*rng.normal(size=shape)).astype(dtype)
                    report = second.direct(x,y)
                    exact = float(np.corrcoef(x.ravel(),y.ravel())[0,1])
                    self.assertAlmostEqual(report['correlation'],exact,12)
                    d = 2*(1-abs(exact))
                    self.assertLessEqual(second.bound(second.project(x),second.project(y)),d+1e-10)
                    self.assertAlmostEqual(second.bound(second.project(x,(1,1,1)),
                                                        second.project(y,(1,1,1))),d,12)

    def test_two_searches_and_exhaustive(self):
        data = samples()
        lookup = data.__getitem__
        summary,hits = first.screen(lookup,len(data),first.RAW)
        old = dict(report=summary,flagged=[dict(pair=list(p),views=hits[p]) for p in sorted(hits)])
        new = second.screen(lookup,len(data))
        second.compare(old,new)
        checked = {}
        for i,j in combinations(range(len(data)),2):
            for name in first.RAW:
                a,b = (second.view(data[k],name) for k in (i,j))
                if a.shape == b.shape and abs(np.corrcoef(a.ravel(),b.ravel())[0,1]) >= .999:
                    checked.setdefault((i,j),[]).append(name)
        self.assertEqual(checked,hits)
        self.assertEqual(hits[0,5],['trimmed'])
        self.assertEqual(hits[0,3],['full','trimmed'])
        for key in ('images','possible','comparable'):
            bad = deepcopy(new)
            bad[key] += 1
            with self.assertRaises(ValueError):
                second.compare(old,bad)
        new['passes']['full']['exact'].clear()
        with self.assertRaises(ValueError):
            second.compare(old,new)

    def test_full_grid_flag_can_be_absent_after_crop(self):
        rng = np.random.default_rng(1234)
        a = np.zeros((28,37,19),'f')
        a[4:-4,3:-3,5:-5] = rng.normal(size=(20,31,9))
        b = a.copy()
        b[-1,0,0] = .001
        doc = second.screen([a,b].__getitem__,2)
        self.assertEqual(doc['flagged'],[dict(pair=[0,1],views=['full'])])
        self.assertEqual(doc['passes']['trimmed']['skipped'],1)

    def test_invalid(self):
        for array in (np.zeros((3,4,5)),np.full((11,12,13),np.nan)):
            with self.assertRaises(ValueError):
                second.project(array)
        with self.assertRaises(ValueError):
            second.interior(np.zeros((14,11,7)))
        with self.assertRaises(ValueError):
            second.direct(np.zeros((8,8,7)),np.zeros((9,8,7)))
