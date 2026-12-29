"""Independent enumeration of decisions from small artificial design tables."""
from fractions import Fraction
from itertools import product
import unittest

from cortex.study import source_composition as mix


def expand(rows):
    ad=[g for g,(x,y) in enumerate(rows) for _ in range(x)]
    cn=[g for g,(x,y) in enumerate(rows) for _ in range(y)]
    total=Fraction(0)
    for i,g in enumerate(ad):
        for j,h in enumerate(cn):
            u=ad[:i]+ad[i+1:]
            v=cn[:j]+cn[j+1:]
            def call(name):
                pos=Fraction(u.count(name),len(u))
                neg=Fraction(v.count(name),len(v))
                return (1 if pos>neg else 0 if pos<neg else Fraction(1,2))
            total+=(call(g)+1-call(h))*Fraction(1,2)
    return total/(len(ad)*len(cn))


def all_rules(rows):
    a,b=map(sum,zip(*rows))
    def balanced(rule):
        tp=sum(x*r for r,(x,y) in zip(rule,rows))
        tn=sum(y*(1-r) for r,(x,y) in zip(rule,rows))
        return (Fraction(tp,a)+Fraction(tn,b))/2
    return max(balanced(rule) for rule in product([0,1],repeat=len(rows)))


class CompositionTests(unittest.TestCase):
    def test_every_small_eligible_two_group_table(self):
        for x,y,z,w in product(range(4),repeat=4):
            if min(x+z,y+w)<2:
                continue
            table=((x,y),(z,w))
            self.assertEqual(mix.best(table),all_rules(table))
            a=mix.held_pair(table)
            self.assertEqual(a['paired'],expand(table))
            self.assertEqual(a['within'],x*y+z*w)
            if x*y+z*w:
                self.assertEqual(a['within_accuracy'],Fraction(1,2))

    def test_only_group_labels(self):
        self.assertEqual(mix.best(((4,0),(0,3))),1)
        self.assertEqual(mix.held_pair(((4,0),(0,3)))['paired'],1)
        self.assertIsNone(mix.held_pair(((4,0),(0,3)))['within_accuracy'])
        self.assertEqual(mix.held_pair(((4,3),))['paired'],Fraction(1,2))

    def test_independent_enumeration_of_planning_example(self):
        table=mix.groups(mix.DEVELOPMENT)
        p=mix.examples()['development']
        self.assertEqual(p['apparent'],all_rules(table))
        self.assertEqual(p['paired'],expand(table))
        self.assertEqual(p['within'],9246)
        self.assertEqual(p['pairs'],19650)

    def test_class_totals_and_device_grouping(self):
        a=mix.groups(mix.HISTORICAL)
        b=mix.groups(mix.HISTORICAL,False)
        self.assertEqual(mix.total(a),mix.total(b))
        self.assertEqual(mix.total(a),(139,194))
        self.assertEqual(mix.capacity(a)['both'],9)
        self.assertEqual(mix.capacity(a)['ceilings'],[[26,20,1,0],[35,40,2,2]])
        self.assertEqual(mix.held_pair(b)['within'],2319)
        self.assertEqual(mix.held_pair(a)['within'],3169)
        self.assertLess(mix.best(a),mix.best(b))
        self.assertLess(mix.held_pair(b)['paired'],mix.best(b))

    def test_empty_single_class_and_invalid_inputs(self):
        for counts in ((),(('A',1,5),),(('B',2,0),),(('C',3,True),),(('',4,5),),(('D',-2,3),)):
            with self.assertRaises(ValueError):
                mix.illustration(counts)
