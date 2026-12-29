"""Agreement vs concordance on synthetic pair grids."""
from copy import deepcopy
import unittest

import numpy as np

from cortex.study.ranking_agreement import NAMES,compare


class TestAgreement(unittest.TestCase):
    def setUp(self):
        self.votes={k:np.array([1.,.5,0.,1.]) for k in NAMES}
        self.ref=dict(columns=list(NAMES),groups={'5':dict(pairs=4,
                    all_pairs=dict(estimate=[.625]*len(NAMES)))})

    def test_equal_estimates_can_disagree(self):
        self.votes['A']=self.votes['E'][[1,0,3,2]]
        records=compare(self.votes,self.ref)
        self.assertEqual(records['A'],dict(higher=2,tied=1,lower=1,disagree_E=4))
        self.assertEqual(records['regional'],dict(higher=2,tied=1,lower=1,disagree_E=0))

    def test_ties_count_as_different(self):
        self.votes['B']=np.array([.5,.5,.5,1.])
        self.assertEqual(compare(self.votes,self.ref)['B']['disagree_E'],2)

    def test_fail_incomplete_duplicates_and_wrong_votes(self):
        for corrupt in [np.full(4,.625),np.array([1.,1.,0.,1.]),np.full(4,np.nan),
                        np.zeros((4,1)),np.ones(5)]:
            self.votes['E']=corrupt
            with self.assertRaises(ValueError):
                compare(self.votes,self.ref)
        with self.assertRaises(ValueError):
            compare({},self.ref)

    def test_refuse_changed_reference(self):
        for field,value in [('pairs',5),('pairs',False),('all_pairs',dict(estimate=[.3]*6))]:
            ref=deepcopy(self.ref)
            ref['groups']['5'][field]=value
            with self.assertRaises(ValueError):
                compare(self.votes,ref)
        self.ref['columns'][1]=self.ref['columns'][0]
        with self.assertRaises(ValueError):
            compare(self.votes,self.ref)
