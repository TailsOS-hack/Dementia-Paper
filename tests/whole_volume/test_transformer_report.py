"""Event denominators and paired calculations on synthetic scores only."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
from cortex.study import transformer_fit as fit,transformer_head as head,center_sampling as split
def experiment(width=5,sizes=(14,14,14),seed=978,fail=True):
    records,features=[],[]
    rng=np.random.default_rng(seed)
    for c,(center,n) in enumerate(zip(split.GROUPS,sizes,strict=True)):
        for j in range(n):
            i=len(records)
            y=j%2
            age=float(rng.uniform(52,92))
            x=rng.normal(size=(4,width))
            x[1]+=y*.6+.2*c
            x[2]+=.25*y
            ratios=rng.dirichlet(np.arange(1,9))
            ok=not fail or j>0
            row=dict(i=i,accepted=ok,origin=dict(center=center,index=j,age=age,y=y),
                     ratios=ratios.tolist())
            features.append(x if ok else None)
            records.append(row)
    return records,features


from cortex.study import transformer_report as report
def artificial(rows,features):
    models=fit.fits(rows,features)
    raw=fit.predict(rows,features,models)
    cuts=fit.calibrations(rows,raw)
    t2=dict(models=models,raw=raw,calibrations=cuts)
    prior={}
    for c,g in enumerate(split.GROUPS):
        ids=[i for i,r in enumerate(rows) if r['origin']['center']==g]
        o=[rows[i]['origin'] for i in ids]
        age=np.array([p['age'] for p in o])
        y=np.array([p['y'] for p in o])
        base={}
        for j,k in enumerate(report.REFERENCE):
            v=np.sin(np.arange(len(ids))+j)+y*.5
            base[k]=dict(raw=v,p=1/(1+np.exp(-v)),threshold=.42,balanced=.55)
        prior[g]=dict(ids=ids,y=y,age=age,models=base)
    return t2,prior


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(fit.data,'WIDTH',5):
            rows,features=experiment(sizes=(18,16,20))
            fitted,prior=artificial(rows,features)
            cls.cases=report.assemble(rows,features,fitted,prior)
            cls.prior=prior
            cls.rows=rows
            cls.tested=report.summarize(cls.cases,reps=91)

    def test_no_missing_center_or_resample(self):
        expected=report.metrics.compare(self.prior,split.GROUPS,91)
        report.baseline_check(self.tested['results'],expected)
        for key in ('results','age','common','calibrated'):
            table=self.tested[key]['overall']
            self.assertEqual(len(table['models']),10)
            self.assertEqual(len(table['contrasts']),10)
            item=table['contrasts']['Stable-V']['coverage']
            self.assertEqual(item['valid'],91)
            self.assertEqual(item['total'],91)
        json.dumps(self.tested,allow_nan=False)

    def test_runtime_draw_count_agrees_with_proof(self):
        with patch.object(report.metrics,'REPS',91):
            self.assertEqual(report.summarize(self.cases),self.tested)
        incompatible=report.metrics.compare(self.prior,split.GROUPS,92)
        with self.assertRaises(ValueError):
            report.baseline_check(self.tested['results'],incompatible)

    def test_common_and_full_denominators(self):
        for g in split.GROUPS:
            tab=self.tested['results'][g]
            n=tab['people']
            subset=self.tested['common'][g]
            self.assertEqual(subset['people'],n-1)
            self.assertEqual(tab['detail']['Stable']['raw_scored'],n-1)
            self.assertEqual(tab['detail']['V']['raw_scored'],n)
            self.assertAlmostEqual(tab['contrasts']['Stable-V']['coverage']['estimate'],-1./n)
            self.assertEqual(subset['contrasts']['Stable-V']['coverage']['estimate'],0.)
        self.assertFalse(self.tested['criteria']['priority'])
        self.assertFalse(self.tested['criteria']['coverage'])

    def test_unavailable_threshold_and_calibration(self):
        cases=deepcopy(self.cases)
        g=split.GROUPS[0]
        methods=cases[g]['models']
        v=methods['Stable']
        v.update(p=np.full_like(v['p'],np.nan),threshold=None,balanced=None)
        reduced=report.summarize(cases,reps=40)
        self.assertIsNone(reduced['calibrated'])
        self.assertIsNotNone(reduced['common'])
        self.assertIsNone(reduced['results']['overall']['contrasts']['Stable-V']['balanced_accuracy']['ci'])
        self.assertIsNotNone(reduced['results']['overall']['contrasts']['Stable-V']['auroc']['ci'])
        self.assertFalse(reduced['criteria']['priority'])
        self.assertFalse(reduced['criteria']['no_collapse'])
        json.dumps(reduced,allow_nan=False)

    def test_thin_age_cells_do_not_enter_average(self):
        cases=deepcopy(self.cases)
        tab=cases[split.GROUPS[0]]
        tab['age'][tab['y']==1]=90.
        self.assertIsNone(report.subset(cases,'age'))
        with self.assertRaises(ValueError):
            report.subset(cases,'unplanned')

    def test_reference_integrity(self):
        values=deepcopy(self.tested['results'])
        values['overall']['models']['E']['auroc']['estimate']=None
        with self.assertRaises(ValueError):
            report.baseline_check(values,self.tested['results'])
        missing=deepcopy(self.cases)
        missing.pop(split.GROUPS[0])
        with self.assertRaises(ValueError):
            report.compare(missing,30)

    def test_technical_fields_and_fails(self):
        items=[]
        for i,r in enumerate(self.rows):
            p=dict(angle=10.,rms=4.,expansion=1.05 if i%2==0 else 1.,margin=2.,
                   patches=180,local=5,error=1.e-14,axes=[132,131,135])
            if r['accepted']:
                item=dict(i=i,accepted=True,properties=p)
            else:
                item=dict(i=i,accepted=False,stage='prior',failure='intake')
            items.append(item)
        groups=report.technical(self.rows,items)
        self.assertEqual(groups['pooled']['included'],51)
        self.assertEqual(groups['pooled']['failures'],{'prior_intake':3})
        self.assertEqual(groups['pooled']['planes'][0],51*132)
        self.assertEqual(groups['pooled']['expanded'],24)
        with self.assertRaises(ValueError):
            report.technical(self.rows,items[::-1])
