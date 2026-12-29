"""Paired repeated acquisition analysis. All examples are fabricated."""
import unittest
from unittest.mock import patch
import numpy as np
from cortex.study import motion_report as r


def record(person,k,p):
    return dict(participant=person,condition=r.CONDITIONS[k],grade=k+1,scored=p is not None,
                p=p,accepted=p is not None,explained=False)


class Motion(unittest.TestCase):
    def test_distinct_missingness_and_one_effect_per_person(self):
        scans=[record(i,k,v) for i,vector in enumerate(
            [[.5,.6,.4],[.2,None,.7],[.4,.8],[None,.5,.4],[.7,.4,None],[.1,.2,.5]])
               for k,v in enumerate(vector)]
        summary,paired = r.summarize(scans,.5,lambda q:None)
        higher = summary['headmotion2']
        self.assertEqual(len(paired),6)
        self.assertEqual(higher['scored'],3)
        self.assertEqual(higher['missing'],1)
        self.assertEqual(higher['standard_only'],1)
        self.assertEqual(higher['motion_only'],1)
        self.assertEqual([higher[k] for k in ['up','down','flips']],[2,1,3])
        self.assertEqual(higher['registered'],0)
        self.assertEqual(higher['rank']['n'],0)
        self.assertAlmostEqual(higher['absolute']['mean'],1/3)
        self.assertEqual(summary['triplets']['acquired'],5)
        self.assertEqual(summary['triplets']['paired'],2)
        self.assertAlmostEqual(summary['triplets']['difference']['mean'],.15)
        with self.assertRaises(ValueError):
            r.summarize(scans+[scans[0]],.5,lambda q:None)

    def test_bad_registration_does_not_change_call(self):
        a,b = record(1,0,.5),record(1,1,.23)
        a['explained']=b['explained']=True
        with patch.object(r.register,'align',side_effect=ValueError('bad')):
            item = r.pair(a,b,.5,lambda q:{})
        self.assertTrue(item['paired'] and item['flip'] and item['attempted'])
        self.assertFalse(item['registered'])
        self.assertEqual(item['failure'],'registration')
        self.assertAlmostEqual(item['absolute'],.27)

    def test_positive_support_can_be_unavailable_for_identical_fields(self):
        a,b=record(1,0,.21),record(1,2,.25)
        a['explained']=b['explained']=True
        x=-np.arange(1,65).reshape(4,4,4)
        successful=dict(mask_dice=1.,usable=True,signed=x,mask=x<0)
        with patch.object(r.register,'align',return_value=successful):
            item=r.pair(a,b,.5,lambda q:dict(signed=x,occ=x<0))
        self.assertIsNone(item['dice'])
        self.assertAlmostEqual(item['rank'],1)
        self.assertFalse(item['flip'])
