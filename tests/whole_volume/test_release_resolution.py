"""Additional numerical flags may not enter planned samples."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path

import numpy as np

from cortex.study import release_resolution as review, competing_check


def records():
    rows = [dict(store=k,index=i,pixel=str(t),source=str(t),objects=[str(t)],clean=str(t))
            for t,(k,i) in enumerate([(0,0),(0,1),(0,2),(1,0),(2,0),(2,1)])]
    rows[3]['pixel'] = rows[0]['pixel']
    identical = [dict(pair=[0,3],matches=['pixel'])]
    flags = [dict(pair=[32,35],views=['full','trimmed']),dict(pair=[33,36],views=['full']),
             dict(pair=[34,37],views=['full','trimmed'])]
    return rows,identical,flags,{(0,0),(1,0)}


def mock(v, frame=None):
    return SimpleNamespace(shape=v.shape,affine=np.eye(4) if frame is None else frame,
                           get_fdata=lambda dtype:v.astype(dtype))


class Extra(TestCase):
    def test_unplanned_only(self):
        a,b,c,d = records()
        blocks,other = review.assess(a,b,c,d)
        self.assertEqual(blocks,[[0,1,2],[0],[0,1]])
        self.assertEqual([r['pair'] for r in other],[[1,4],[2,5]])
        for held in [(0,1),(0,2),(2,0)]:
            with self.assertRaises(ValueError):
                review.assess(a,b,c,d | {held})

    def test_competing_sample_search(self):
        a,_,_,_ = records()
        with patch.object(competing_check,'read',return_value={'records':a}), \
             patch.object(review,'verified',return_value=[{0,1,2},{0},{0,1}]):
            self.assertEqual(competing_check.held_archives(Path('.'),{'0','3'}),set('012345'))
            with self.assertRaises(ValueError):
                competing_check.held_archives(Path('.'),{'0','1','3'})

    def test_pilot_or_repeated_or_missing(self):
        a,b,c,d = records()
        for replacement in ([31,36],[32,36],[33,35],[33,34],[33,38],[34,37]):
            wrong = deepcopy(c)
            wrong[1]['pair'] = replacement
            with self.assertRaises(ValueError):
                review.assess(a,b,wrong,d)
        with self.assertRaises(ValueError):
            review.assess(a,b,c[1:],d)
        c[0]['views'].remove('trimmed')
        with self.assertRaises(ValueError):
            review.assess(a,b,c,d)

    def test_unflagged_equality_requires_review(self):
        for name in ('pixel','source','clean','objects'):
            entries,exact,high,planned = records()
            entries[1][name] = entries[4][name]
            with self.assertRaises(ValueError):
                review.assess(entries,exact,high,planned)

    def test_physical_mismatch(self):
        x = np.arange(20*14*31,dtype='f').reshape((20,14,31))
        y = x*2+1
        first = mock(x)
        doc = review.physical(first,mock(y),['full','trimmed'])
        self.assertLess(doc['trimmed']['distance'],1e-10)
        for other in [mock(x),mock(y,np.diag([1.01,1.,1.,1.])),mock(x[:-1]),
                      mock(np.random.default_rng(5).normal(size=x.shape))]:
            with self.assertRaises(ValueError):
                review.physical(first,other,['full','trimmed'])
        with self.assertRaises(ValueError):
            review.physical(first,mock(y),['full'])

    def test_edge_nonzero_pixel(self):
        x = np.zeros((13,17,23))
        x[3:-2,3:-2,3:-2]=1.
        y = x.copy()
        y[-1,0,0] = .0001
        self.assertIsNone(review.physical(mock(x),mock(y),['full'])['trimmed'])
        with self.assertRaises(ValueError):
            review.physical(mock(x),mock(y),['full','trimmed'])
