"""Synthetic refit analysis with held-out groups and nonqualifying cutoffs."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
import torch

from cortex.study import (reconciled_audit as audit, reconciled_lock as seal,
                          reconciled_report as report)
from test_center_training import logs, roster


def examples():
    rows = roster()
    raw = logs(rows)
    for i, (row, record) in enumerate(zip(rows,raw,strict=True)):
        for key, block in record.items():
            if not row['accepted']:
                record[key] = {}
            else:
                group = {k:block[k] for k in ('A','B','E','V','J')}
                for k in ('E','V'):
                    group['Adaptive'+k] = [z + .02*(i%5) for z in block[k]]
                record[key] = group
    return rows, raw


class Revised(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.rows, cls.raw = examples()
        cls.rules = seal.rules(cls.rows,cls.raw)
        cls.result = report.assessment(cls.rows,cls.raw,cls.rules,113)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_manual_and_computed_counts(self):
        self.assertEqual(audit.calibration(self.rows,self.raw,self.rules),28)
        checked = audit.statistics(self.rows,self.raw,self.rules,self.result,113)
        self.assertGreater(checked,1000)
        for name in seal.ALL:
            info = self.result['overall']['models'][name]
            self.assertAlmostEqual(info['coverage']['estimate'],11/12)
            self.assertIsNone(info['balanced_accuracy']['estimate'])
            self.assertEqual(info['balanced_accuracy']['valid'],0)
            self.assertGreaterEqual(info['minimum']['estimate'],0)
            self.assertLessEqual(info['minimum']['estimate'],5/6)
            self.assertEqual(info['minimum']['valid'],113)
            self.assertEqual(self.result['Besga']['detail'][name]['zero']['ad_failures'],1)

    def test_off_by_one_denominator(self):
        changed = deepcopy(self.result)
        changed['Besga']['detail']['V']['zero']['ad'] -= 1
        with self.assertRaises(ValueError):
            audit.statistics(self.rows,self.raw,self.rules,changed,113)

    def test_unknown_cutoff_and_train_leak(self):
        for field, v in [('threshold', .5),('n', 22),('available', 24),('balanced', .1)]:
            edited = deepcopy(self.rules)
            edited['3']['models']['V'][field] = v
            with self.assertRaises(ValueError):
                audit.calibration(self.rows,self.raw,edited)
        altered = deepcopy(self.rules)
        altered['3']['source'][0][1] = 3
        with self.assertRaises(ValueError):
            audit.calibration(self.rows,self.raw,altered)
        altered['3']['source'][0] = [28,3]
        with self.assertRaises(ValueError):
            report.assessment(self.rows,self.raw,altered,17)

    def test_absence_of_contrast_and_wrong_tail(self):
        for subkey in ('estimate','ci','valid','constant','total'):
            changed = deepcopy(self.result)
            target = changed['overall']['contrasts']['AdaptiveE-E']['minimum']
            target[subkey] = {'estimate':64.,'ci':[.9, .2],'valid':7,'total':5,
                              'constant':not target['constant']}[subkey]
            with self.assertRaises(ValueError):
                audit.statistics(self.rows,self.raw,self.rules,changed,113)
        changed['overall']['contrasts'].pop('B-A')
        with self.assertRaises(ValueError):
            audit.statistics(self.rows,self.raw,self.rules,changed,113)

    def test_scores_bound_to_denominator(self):
        for i, key, v in [(0,'1',{}),(9,'2',{'A':[.5]*3}), (0,'2',{}), (0,'2',{'A':[.2]*2})]:
            altered = deepcopy(self.raw)
            altered[i][key] = v
            with self.assertRaises(ValueError):
                seal.assignments(self.rows,altered)
        for bad in [[0.]*4, [1.,2.,np.nan], [[0.]*3], [False]*3]:
            altered = deepcopy(self.raw)
            altered[0]['2']['V'] = bad
            with self.assertRaises(ValueError):
                seal.assignments(self.rows,altered)

    def test_calibration_does_not_use_omitted_source(self):
        for mask in (3,5,6):
            raw = deepcopy(self.raw)
            rows = deepcopy(self.rows)
            for i,row in enumerate(rows):
                if not mask & audit.history.BITS[row['origin']['center']]:
                    row['origin']['y'] = 1-row['origin']['y']
                    for item in raw[i].values():
                        for name in item:
                            item[name] = [-v for v in item[name]]
            self.assertEqual(seal.rules(rows,raw)[str(mask)],self.rules[str(mask)])

    def test_paired_aggregate_changes(self):
        before = (self.result,self.result)
        changes = report.shift(before,self.result)
        self.assertEqual(audit.shift(before,self.result,changes),56)
        for arm in seal.ALL:
            self.assertEqual(changes[arm]['minimum']['difference'],0.)
            self.assertIsNone(changes[arm]['balanced_accuracy']['difference'])
        changes['B']['coverage']['after'] = 0.
        with self.assertRaises(ValueError):
            audit.shift(before,self.result,changes)

    def test_scalar_control(self):
        rng = np.random.default_rng(934)
        for _ in range(37):
            r = dict(ratios=rng.random(8))
            model = dict(kind='J',mean=rng.random(5),spread=np.maximum(rng.random(5),.001),
                         coef=rng.normal(size=6))
            x = seal.design.shape_terms([r['ratios']])
            self.assertAlmostEqual(float(seal.design.logits(x,model)[0]),audit.regional(r,model),12)
