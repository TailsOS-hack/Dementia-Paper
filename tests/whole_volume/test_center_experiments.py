"""Artificial reports with deliberate missingness for the L1 secondary endpoints."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cortex.study import (center_experiments as ex,center_stress as checks,
                          center_statistics as metrics,center_sampling as design)
from cortex.study.prepare import digest


def rule(bad=False):
    return dict(threshold=None if bad else .6,balanced=.5)


def case(value=.45,bad=False):
    value=float(value)
    return dict(raw=value-.5,p=value,call=None if bad else value>=.6)


def data(n=12):
    rows=[]
    for i in range(n):
        y=i%2
        r=dict(i=i,y=y,scores={})
        for key in checks.CONDITIONS:
            value=.25+.6*y
            if key!='original':
                value+=.02
            if key=='motion':
                value-=.35*y
            r['scores'][key]={k:case(value,k=='V') for k in checks.CLASSES}
        rows.append(r)
    return rows


def cuts():
    return {k:rule(k=='V') for k in checks.CLASSES}


class CenterExperiments(unittest.TestCase):
    def test_stratified_estimates_retain_failures(self):
        y=np.array([1,0,1,0,1,0])
        draws=metrics.counts(y,204,75)
        x=[1,None,2,None,3,6]
        points,n=ex.estimate(x,draws)
        self.assertEqual(n,4)
        a=np.array(x,float)
        for i,f in enumerate(draws):
            sample=np.repeat(a,f)
            self.assertEqual(points[i],np.nanmean(sample))
        info=ex.describe(x,draws)
        self.assertEqual(info['median'],2.5)
        self.assertEqual(info['missing'],2)
        self.assertEqual(info['estimate'],3.)
        empty=ex.describe([None]*6,draws)
        self.assertIsNone(empty['estimate'])
        self.assertIsNone(empty['sd'])
        self.assertIsNone(empty['ci'])
        self.assertEqual(empty['valid'],0)

    def test_comparison_joins_within_person(self):
        a=[.4,.1,.4,None]
        b=[.6,.2,None,.2]
        out=ex.difference(a,b,'signed')
        self.assertAlmostEqual(out[0],-.2)
        self.assertEqual(out[2:],[None,None])
        self.assertEqual(ex.difference([True,False,None],[False,False,True],'flip'),[1,0,None])
        with self.assertRaises(ValueError):
            ex.difference(a,b,'flip')
        self.assertEqual(ex.column([{'a':{'b':.3}},{},dict(a=None)],'a.b'),[.3,None,None])
        self.assertEqual(checks.linked_mean([[1,None,3],[2,3,None],[3,4,5]]),[2,None,None])

    def test_limited_branches_preserve_the_cutoff(self):
        rows=data()
        y=np.array([r['y'] for r in rows])
        age=np.arange(len(rows))+59
        a=[dict(E=dict(full=case(.2+.6*label),limited=case(.4))) for label in y]
        points,report=ex.ablate(a,'E',rule(),y,age,metrics.counts(y,231,60))
        self.assertEqual(report['limited']['call_change']['changed'],6)
        self.assertTrue(report['limited']['threshold']['collapsed'])
        self.assertEqual(points['full']['balanced_accuracy'][0],1.)
        self.assertEqual(points['limited']['balanced_accuracy'][0],.5)
        self.assertEqual(points['limited']['auroc'][0],.5)

    def test_header_prevents_wrong_group(self):
        for group in design.GROUPS:
            m=ex.mask_for(group)
            self.assertNotIn(group,design.groups(m))
            row=dict(i=0,origin=dict(center=group),accepted=True)
            header,failure=ex.subject(row,[{str(m):{'E':[1],'V':[2]}}])
            self.assertIsNone(failure)
            self.assertEqual(header['mask'],m)
            with self.assertRaises(ValueError):
                ex.subject(row,[{str(m):{'E':[1]}}])
        with self.assertRaises(ValueError):
            ex.mask_for('external')

    def test_file_integrity(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'stats.json'
            ex.pin(f,{'value':3})
            ex.pin(f,{'value':3})
            with self.assertRaises(ValueError):
                ex.pin(f,{'value':.2})
            with self.assertRaises(ValueError):
                ex.pin(f,{'value':float('nan')})
            file=Path(d)/'data.npz'
            np.savez(file,x=np.zeros((10,64,64,64),'f'))
            ref=digest(file)
            with self.assertRaises(ValueError):
                checks.tensor(file,ref)
            np.savez(file,x=np.ones((10,64,64,64),'f'))
            with self.assertRaises(ValueError):
                checks.tensor(file,ref)
            self.assertEqual(checks.tensor(file,digest(file)).shape,(10,64,64,64))

    def test_degraded_calls_and_denominators(self):
        rows=data()
        rows[0]['scores']['motion']={}
        r=checks.stress_summary(rows,cuts(),100)
        self.assertEqual(r['people'],12)
        a=r['analysis']['A']
        self.assertEqual(a['conditions']['motion']['threshold']['cn_failures'],1)
        self.assertEqual(a['conditions']['motion']['change']['flip']['changed'],6)
        self.assertAlmostEqual(a['mean']['balance']['estimate'],(1.+1.+5./12)/3.)
        self.assertEqual(a['mean']['raw_drift']['n'],11)
        self.assertEqual(a['mean']['flip']['missing'],1)
        self.assertIsNone(r['analysis']['V']['mean']['balance']['estimate'])
        self.assertIsNotNone(r['analysis']['V']['mean']['drift']['estimate'])
        self.assertEqual(r['contrasts']['V-E']['raw_drift']['estimate'],0.)
        self.assertIsNone(r['contrasts']['V-E']['clean']['estimate'])
        json.dumps(r,allow_nan=False)

    def test_unavailable_view_affects_every_arm(self):
        rows=data()
        rows[0]['scores']['motion'].pop('A')
        with self.assertRaises(ValueError):
            checks.stress_summary(rows,cuts(),30)
        rows[0]['scores']['motion']={}
        rows[0]['scores']['original']={}
        with self.assertRaises(ValueError):
            checks.stress_summary(rows,cuts(),30)
        with self.assertRaises(ValueError):
            checks.score_views({},[],[(dict(origin=dict(center='COB')), {})])

    def test_mci_never_computes_accuracy(self):
        rows=[]
        for i in range(15):
            r=dict(source='first' if i<5 else 'second',accepted=i<12)
            if r['accepted']:
                r.update(scores={k:case(.82,k=='V') for k in checks.CLASSES},maps={},
                         agreement=dict(dice=.4,rank=.3))
            rows.append(r)
        with patch.object(checks.statistics,'evaluate',side_effect=AssertionError('binary truth')):
            summary=checks.stratified_mci(rows,cuts())
        combined=summary['combined']
        self.assertEqual(combined['eligible'],15)
        self.assertEqual(combined['accepted'],12)
        self.assertIsNone(combined['models']['V']['decisions'])
        self.assertEqual(combined['models']['A']['decisions']['above'],12)
        self.assertEqual(combined['paired']['B-A']['missing'],3)
        self.assertNotIn('accuracy',json.dumps(summary,allow_nan=False))
        rows[0]['y']=1
        with self.assertRaises(ValueError):
            checks.descriptive(rows,cuts(),70)

    def test_zero_available_mci(self):
        a=checks.descriptive([dict(source='one',accepted=False)],cuts(),20)
        self.assertEqual(a['models']['V']['available'],0)
        self.assertEqual(a['maps']['rank']['n'],0)
        self.assertIsNone(a['models']['A']['decisions']['fraction'])
