"""Independent pair differences and loss of coverage in mock volunteer series."""
import json
import unittest

import numpy as np
from cortex.study import local_technical as tech


def artificial(n=12):
    current,old=[],[]
    rule=dict(slope=1.,offset=0.,threshold=.48)
    for j in range(n):
        for t,cond in enumerate(tech.original.CONDITIONS):
            a=dict(person=j,condition=cond,error=0.)
            b=a.copy()
            if j!=0 or t!=2:
                by_name={name:tech.decision(j*.2+i*t*.05,rule) for i,name in enumerate(tech.METHODS)}
                a['scores']=by_name
                b['scores']=dict(E=by_name['J'],V=by_name['V'])
            current.append(a)
            old.append(b)
    return current,old


class Technical(unittest.TestCase):
    def test_direction_and_denominators(self):
        rows,base=artificial()
        previous=tech.original.evaluate(base,'motion',reps=91)
        current=tech.summarize(rows,'motion',None,previous,91)
        self.assertEqual(current['failed'],1)
        block=current['conditions']['headmotion2']
        self.assertEqual(block['contributing'],11)
        self.assertEqual(len(block['models']),6)
        delta=block['contrasts']['Pair-J']
        self.assertAlmostEqual(delta['raw_drift']['estimate'],-.1)
        self.assertAlmostEqual(delta['relative']['estimate'],-.1/np.std(.2*np.arange(1,12),ddof=1))
        self.assertAlmostEqual(block['contrasts']['Pair-V']['raw_drift']['estimate'],-.2)
        self.assertEqual(block['models']['V'],previous['conditions']['headmotion2']['analysis']['models']['V'])
        json.dumps(current,allow_nan=False)

    def test_changed_record(self):
        rows,base=artificial()
        previous=tech.original.evaluate(base,'motion',reps=70)
        rows[0]['scores']['V']['raw']+=.001
        with self.assertRaises(ValueError):
            tech.summarize(rows,'motion',None,previous,70)
        del rows[0]['scores']['Grid']
        with self.assertRaises(ValueError):
            tech.adapt(rows,'Pair','V')

    def test_always_withhold_on_missing_comparison(self):
        clinical=dict(criteria=dict(above_J=True,above_V=True,coverage=True,varied=True,
                                   class_goals=False))
        arm=dict(models={'Pair':{}},contrasts={'Pair-J':{'relative':{'estimate':None}}})
        scanner=dict(conditions={'across':arm})
        motion=dict(conditions={'headmotion2':arm})
        self.assertFalse(tech.priority(clinical,scanner,motion)['priority'])
        arm['contrasts']['Pair-J']['relative']['estimate']=-.2
        self.assertTrue(tech.priority(clinical,scanner,motion)['priority'])
        self.assertFalse(tech.priority(clinical,scanner,motion)['external_validation'])
        clinical['criteria']['coverage']=False
        self.assertFalse(tech.priority(clinical,scanner,motion)['priority'])

    def test_no_decision_under_missing_threshold(self):
        cut=dict(slope=1.,offset=0.,threshold=None)
        self.assertIsNone(tech.decision(.2,cut)['call'])
        cut.update(slope=None,offset=None)
        self.assertIsNone(tech.decision(.2,cut)['p'])
        with self.assertRaises(ValueError):
            tech.decision(float('inf'),cut)
