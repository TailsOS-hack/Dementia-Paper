"""Revised and historical models must see the same paired acquisitions."""
from copy import deepcopy
from unittest import TestCase

from cortex.study import reconciled_technical as tech
from test_group_technical import example


class Replays(TestCase):
    def test_identical_arms(self):
        for mode in ('motion','harmony'):
            for fail in (True,False):
                data,_,links,expected,rules = example(mode,fail)
                doc = tech.comparisons(data,deepcopy(data),rules,rules,mode,links,expected,71)
                self.assertEqual(set(doc),{'E','V','AdaptiveE','AdaptiveV','withinE','withinV'})
                for k,d in doc.items():
                    self.assertEqual(d['checks']['summaries'],102)
                    for name, cell in d['summary']['conditions'].items():
                        score = cell['analysis']['contrasts']['V-E']['raw_drift']
                        self.assertEqual(score['estimate'],0.)
                        self.assertTrue(score['constant'])

    def test_mismatches(self):
        data,mode,links,expected,rules = example('harmony')
        for key,wrong in [('person',-1),('condition','other'),('scores',{})]:
            bad = deepcopy(data)
            next(row for row in bad if 'scores' in row)[key] = wrong
            with self.assertRaises(ValueError):
                tech.paired_rows(data,bad,'E','V')
        for key in ('acquired','replays','failed','scored'):
            bad = deepcopy(expected)
            bad[key] = -1
            with self.assertRaises(ValueError):
                tech.comparisons(data,data,rules,rules,mode,links,bad,71)

    def test_label_slots_and_order(self):
        data = example('motion')[0]
        new = deepcopy(data)
        for row in new:
            if 'scores' in row:
                row['scores']['AdaptiveV']['raw'] += .4
        output = tech.paired_rows(data,new,'V','AdaptiveV')
        for row in output:
            if 'scores' in row:
                self.assertAlmostEqual(row['scores']['V']['raw'] - row['scores']['E']['raw'],.4)
        with self.assertRaises(ValueError):
            tech.paired_rows(data,new[:-1],'E','V')
        with self.assertRaises(ValueError):
            tech.paired_rows(data,new,'E','unknown')
