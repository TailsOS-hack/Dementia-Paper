"""Cross-center estimands and phase-specific failure tests on simulated profiles."""
from copy import deepcopy
from unittest import TestCase
import json

import numpy as np
from cortex.study import local_report as report


def sample():
    rng=np.random.default_rng(89133)
    rows=[]
    features=[]
    prior={}
    for g,n in zip(report.CENTERS,(14,18,22),strict=True):
        age=rng.uniform(60.,84.,n)
        labels=np.arange(n)%2
        idx=[]
        for j,y in enumerate(labels):
            ok=j!=0
            idx.append(len(rows))
            rows.append(dict(i=len(rows),accepted=ok,
                    origin=dict(center=g,index=j,y=int(y),age=float(age[j]))))
            features.append(rng.normal(size=61)+.22*y if ok else None)
        models={}
        for name in report.PRIOR:
            v=rng.normal(size=n)+.4*labels
            v[0]=np.nan
            models[name]=dict(raw=v,p=1./(1+np.exp(-v)),threshold=.32,balanced=.65)
        prior[g]=dict(ids=idx,y=labels,age=age,models=models)
    lock=report.job.train_all(rows,features)
    return rows,prior,lock


class ComparisonsTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.prior,cls.lock=sample()
        cls.cases=report.assemble(cls.rows,cls.lock,cls.prior)

    def test_same_draws_methods_and_denominator(self):
        results=report.compare(self.cases,117)
        original=report.stats.compare(self.prior,report.CENTERS,117)
        report.checks.baseline_check(results,original)
        for group in ('overall','brainlat',*report.CENTERS):
            s=results[group]
            self.assertEqual(len(s['models']),8)
            self.assertEqual(len(s['contrasts']),8)
            self.assertEqual(s['contrasts']['Pair-J']['coverage']['estimate'],0.)
            self.assertEqual(s['contrasts']['Pair-V']['balanced_accuracy']['total'],117)
            if group in report.CENTERS:
                self.assertEqual(s['detail']['Pair']['raw_scored'],s['people']-1)
        bad=deepcopy(original)
        bad['overall']['models']['E']['auroc']['total']=112
        with self.assertRaises(ValueError):
            report.checks.baseline_check(results,bad)
        self.assertFalse(report.criteria(results)['external_validation'])
        json.dumps(results,allow_nan=False)

    def test_missing_primary_policy(self):
        trial=deepcopy(self.cases)
        trial[report.CENTERS[0]]['models']['Pair']['threshold']=None
        results=report.compare(trial,33)
        self.assertFalse(report.criteria(results)['varied'])
        self.assertFalse(report.criteria(results)['class_goals'])
        self.assertFalse(report.criteria(results)['above_J'])
        focal=results['overall']['contrasts']['Pair-J']
        self.assertIsNone(focal['balanced_accuracy']['estimate'])
        self.assertIsNotNone(focal['auroc']['estimate'])
        self.assertIsNotNone(focal['zero_rule_balanced_accuracy']['estimate'])

    def test_mixed_age_or_label_and_scores(self):
        for col in ('y','age','ids'):
            previous=deepcopy(self.prior)
            previous[report.CENTERS[1]][col][1]+=1
            with self.assertRaises(ValueError):
                report.assemble(self.rows,self.lock,previous)
        bad=deepcopy(self.lock)
        bad['calibrations']['6']['source'].append([2,4])
        with self.assertRaises(ValueError):
            report.assemble(self.rows,bad,self.prior)

    def test_zero_and_missing_maps(self):
        summaries=[]
        for g in report.CENTERS:
            summaries.append(dict(center=g,valid=False))
            summaries.append(dict(center=g,valid=True,blocks=[0.,0.,0.],local=False,diffuse=False,
                            rank=None,dice=None,zero=[1,1],difference=0.,error=.0))
            summaries.append(dict(center=g,valid=True,blocks=[-.5,1.,-.5],local=True,diffuse=True,
                            rank=.3,dice=.5,zero=[0,0],difference=1.,error=.0))
        total=report.map_summary(summaries)['all']
        self.assertEqual(total['planned'],9)
        self.assertEqual(total['scored'],6)
        self.assertEqual(total['absolute'],[.25,.5,.25])
        self.assertEqual(total['dice']['n'],3)
        self.assertEqual(total['zero'],[3,3])
        self.assertEqual(total['difference']['mean'],.5)
