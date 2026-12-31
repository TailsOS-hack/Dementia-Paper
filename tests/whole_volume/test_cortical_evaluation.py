"""Artificial examples for the paired cortical calibration and verification path."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
import torch

from cortex.study import cortical_check as audit, cortical_lock as seal, cortical_report as report
from test_center_training import cube
from test_cortical_training import records


def example():
    rows = records()
    rng = np.random.default_rng(81)
    raw = []
    for r in rows:
        if not r['accepted']:
            r.update(stage='intake')
        info = {}
        for k in seal.design.SPLITS:
            if k&seal.design.group_key(r['origin']['center']):
                continue
            z = r['origin']['y']+.7*rng.normal()
            info[str(k)] = {a:(z+.3*rng.normal(size=3 if a in seal.models.ARMS else 1)).tolist()
                            for a in seal.ALL} if r['accepted'] else {}
        raw.append(info)
    return rows, raw


class Comparison(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.rows,cls.raw = example()
        cls.cuts = seal.rules(cls.rows,cls.raw)
        cls.result = report.evaluate(cls.rows,cls.raw,cls.cuts,131)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_threshold_and_metric_reconstruction(self):
        self.assertEqual(audit.calibration(self.rows,self.raw,self.cuts),28)
        n = audit.statistics(self.rows,self.raw,self.cuts,self.result,131)
        self.assertGreater(n,1000)
        aggregate = self.result['overall']
        for methods in self.cuts.values():
            self.assertTrue(all(t['threshold'] is None for t in methods['models'].values()))
        for arm,metrics in aggregate['models'].items():
            self.assertAlmostEqual(metrics['coverage']['estimate'],11/12)
            self.assertIsNone(metrics['balanced_accuracy']['estimate'])
        change = aggregate['contrasts']['Temporal-Matched']['auroc']['estimate']
        direct = [self.result[g]['contrasts']['Temporal-Matched']['auroc']['estimate']
                  for g in audit.SOURCES]
        self.assertAlmostEqual(change,np.mean(direct))
        self.assertEqual(report.flow(self.rows),dict(planned=36,prior=33,supported=33,lost=0,
                                                    ad=18,available_ad=15))

    def test_block_unplanned_scores(self):
        raw = deepcopy(self.raw)
        raw[9]['6']['Temporal'] = [0.,0.,0.]
        with self.assertRaises(ValueError):
            seal.rules(self.rows, raw)
        raw = deepcopy(self.raw)
        raw[0]['3'] = raw[0].pop('6')
        with self.assertRaises(ValueError):
            seal.rules(self.rows,raw)
        wrong = deepcopy(self.cuts)
        wrong['6']['source'][0][0] = 0
        with self.assertRaises(ValueError):
            report.evaluate(self.rows,self.raw,wrong,13)
        with self.assertRaises(ValueError):
            audit.calibration(self.rows,self.raw,wrong)

    def test_rate_and_interval_tampering(self):
        bad = deepcopy(self.result)
        bad['overall']['contrasts']['Temporal-Matched']['auroc']['ci'][1] += .004
        with self.assertRaises(ValueError):
            audit.statistics(self.rows,self.raw,self.cuts,bad,131)

    def test_independent_control_score(self):
        fit = seal.models.fit_controls(self.rows)['6']
        for r in self.rows[:8]:
            for k, spec in fit['models'].items():
                value = audit.control(r,k,spec)
                z = seal.design.logits([seal.models.measures(r,k)],spec)[0]
                self.assertAlmostEqual(value,z,places=12)

    def test_forward_paths_and_shifted_share(self):
        x = cube()
        field = x[:,2:3]*6.
        ids = seal.design.partition(self.rows,6)
        members = {a:[seal.models.initialize(a,self.rows,ids,k) for k in (101,307,809)]
                   for a in seal.models.ARMS}
        with torch.no_grad():
            for m in members['Temporal']:
                m.regional.weight[:] = .2
        scores, err = seal.explicit(members,x,field,float(field.mean()))
        self.assertEqual(set(scores),set(members))
        self.assertLess(err,1.e-5)
        with self.assertRaises(ValueError):
            seal.explicit(members,x,field,float(field.mean())+.01)
        with self.assertRaises(ValueError):
            seal.explicit({'Matched':members['Temporal']},x,field,float(field.mean()))
