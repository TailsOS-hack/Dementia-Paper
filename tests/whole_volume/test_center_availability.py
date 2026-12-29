"""Artificial missing ranks. No scans, scores or fitted weights from the study."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from unittest import TestCase

import numpy as np

from cortex.study import center_availability as qa,availability_report as report


def brute(y,values):
    # Enumerate placements below and above the known scores, including observed ties.
    ranks=[]
    empty=[i for i,k in enumerate(values) if not np.isfinite(k)]
    for missing in product(range(-2,3),repeat=len(empty)):
        a=list(values)
        for i,k in zip(empty,missing,strict=True):
            a[i]=k
        pairs=[int(a[i]>=a[j])+int(a[i]>a[j]) for i in range(len(y)) for j in range(len(y))
               if y[i]==1 and y[j]==0]
        ranks.append(Fraction(sum(pairs),2*len(pairs)))
    return min(ranks),max(ranks)


class Bounds(TestCase):
    def test_complete_grid(self):
        y=[1,0,1,0]
        for z in product([-1,0,1,None],repeat=4):
            v=np.array(z,float)
            try:
                expected=brute(y,v) if np.isfinite(v[::2]).any() and np.isfinite(v[1::2]).any() else None
                if expected is None:
                    with self.assertRaises(ValueError):
                        qa.endpoints(y,v)
                    continue
                n,p=qa.endpoints(y,v)
                self.assertEqual((p['lower'],p['upper']),expected)
                self.assertEqual(p['upper']-p['lower'],Fraction(n['unseen_pairs'],4))
                self.assertEqual(n['observed_pairs'],n['ties']+n['wins']+n['losses'])
            except AssertionError as error:
                raise AssertionError('Failed a finite missingness pattern') from error

    def test_paired_extreme_orderings(self):
        y=[0,1,0,1,0,1]
        first=[0,0,np.nan,np.nan,-1,0]
        second=[1,0,np.nan,np.nan,0,-1]
        a,b=brute(y,first),brute(y,second)
        out=qa.difference(qa.endpoints(y,first)[1],qa.endpoints(y,second)[1])
        self.assertEqual(out['lower'],a[0]-b[1])
        self.assertEqual(out['upper'],a[1]-b[0])
        self.assertEqual(out['upper']-out['lower'],Fraction(10,9))

    def test_extreme_floats_without_addition(self):
        high=np.finfo(float).max
        diag,z=qa.endpoints([1,0,1,0,1,0],[high,high,-high,0,None,None])
        self.assertEqual(diag['ties'],1)
        self.assertEqual(z['observed'],Fraction(3,8))
        self.assertEqual(z['lower'],Fraction(1,6))

    def test_all_records_and_ties(self):
        n,v=qa.endpoints([0,0,1,1],[.9,.9,.9,.9])
        self.assertEqual(n['ties'],4)
        self.assertEqual(set(v.values()),{Fraction(1,2)})
        self.assertEqual(qa.numbers(v)['width'],0)

    def test_intake_and_anatomy_are_disjoint(self):
        d=qa.stages([1,1,0,0,0,1],[True,False,True,True,False,True],
                    [False,False,True,False,False,True])
        self.assertEqual(d['pairs'],dict(total=9,after_intake=4,scored=1,
                                         lost_at_intake=5,lost_after_intake=3))
        for name in ('cn','ad'):
            self.assertEqual(d[name]['maximum'],1/3)
        for t,f in (([1,0],[True,False]),([True,False],[True,True]),
                    ([True,False],[True,False])):
            with self.assertRaises(ValueError):
                qa.stages([1,0],t,f)

    def test_calibration_bound(self):
        for n in range(1,282):
            low=next(i for i in range(n+1) if Fraction(i,n)>=Fraction(9,10))
            self.assertTrue(qa.floor(n,low)['possible'])
            self.assertEqual(qa.floor(n,low-1)['shortfall'],1)
            self.assertEqual(qa.floor(n,0)['required'],low)
        for values in ((0,0),(1,-1),(1,2),(True,True)):
            with self.assertRaises(ValueError):
                qa.floor(*values)

    def test_bad_inputs(self):
        for x,y in (([1,0],[2.,np.inf]),([0,0],[2.,0.]),([1,0,1],[1.,1.]),
                    ([1,0],[1.,np.nan]),([1,0],[np.nan,0.])):
            with self.assertRaises(ValueError):
                qa.endpoints(x,y)
        with self.assertRaises(ValueError):
            qa.verified_value(dict(observed=.2),dict(estimate=.1999))


def artificial():
    rng=np.random.default_rng(150432)
    rows,scores=[],[]
    for group in report.CENTERS:
        for y,n in enumerate(report.check.COUNTS[group]):
            for j in range(n):
                skip=group=='CLB' and j<(20 if y else 8)
                first=skip and j%2==0
                person=dict(center=group,index=len(rows),age=int(rng.integers(52,90)),
                            issues=['simulated'] if first else [],y=y)
                entry=dict(i=len(rows),origin=person,accepted=not skip)
                if skip:
                    entry.update(stage='intake' if first else 'anatomy',failure='simulation')
                rows.append(entry)
                result={}
                for m in report.lock.sampling.SPLITS:
                    if report.lock.sampling.group_key(group)&m:
                        continue
                    signal=2*y-1+rng.normal()
                    methods=('T_all',) if skip else report.lock.ALL_KINDS
                    result[str(m)]={k:rng.normal(signal,.75,3 if k in report.lock.nets.ARMS
                                     else 1).astype('f').tolist() for k in methods}
                scores.append(result)
    cuts=report.lock.compute(rows,scores)
    cases=report.base.assemble(rows,scores,cuts)
    for g in report.CENTERS[1:]:
        cases[g]['models']['P1']=deepcopy(cases[g]['models']['V'])
    return rows,scores,cuts,cases


class Comparison(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.scores,cls.cuts,cls.cases=artificial()
        cls.summary=report.evaluate(cls.rows,cls.cases,cls.cuts)
        cls.orig=report.base.report.compare(cls.cases,report.CENTERS,31)

    def test_planned_rejections_confirm_against_parent(self):
        report.confirm(self.summary,self.orig)
        self.assertEqual(self.summary,json.loads(json.dumps(self.summary,allow_nan=False)))
        for mask in ('3','5','6','7'):
            expected=mask=='3'
            z=self.summary['calibration'][mask]
            self.assertIs(z['imaging']['possible'],expected)
            for arm,d in z['methods'].items():
                self.assertIs(d['cutoff'],expected or arm=='T_all')

    def test_conditional_rank_does_not_supply_a_decision(self):
        for name in ['Besga','COB']:
            self.assertIsNone(self.orig[name]['detail']['V']['threshold'])
            self.assertIsNotNone(self.orig[name]['models']['V']['auroc']['estimate'])
        self.assertIsNone(self.orig['overall']['contrasts']['B-A']['balanced_accuracy']['estimate'])
        self.assertIsNotNone(self.orig['overall']['contrasts']['B-A']['zero_rule_balanced_accuracy']['estimate'])
        result=self.summary['bounds']
        for target in result['planned']:
            first,alt=[result[k][target] for k in qa.SETS]
            self.assertEqual(first['models']['T_all']['width'],0)
            self.assertEqual(first['models']['E']['observed'],alt['models']['E']['observed'])
            self.assertEqual(first['contrasts']['B-A']['width'],2*first['models']['E']['width'])
            self.assertLessEqual(alt['models']['V']['width'],first['models']['V']['width'])
        self.assertNotIn('P1',result['planned']['overall']['models'])
        self.assertIn('P1',result['planned']['brainlat']['models'])

    def test_do_not_pool_centers(self):
        table=self.summary['bounds']['planned']
        rates=[table[g]['models']['E']['lower'] for g in report.CENTERS]
        self.assertAlmostEqual(table['overall']['models']['E']['lower'],sum(rates)/3)
        self.assertAlmostEqual(table['brainlat']['models']['E']['lower'],sum(rates[1:])/2)
        self.assertAlmostEqual(table['overall']['models']['E']['width'],
                               table['CLB']['models']['E']['width']/3)

    def test_tampered_calibration_and_ranks(self):
        for key in ['n','ad','positive_available','available','threshold']:
            with self.subTest(field=key):
                cuts=deepcopy(self.cuts)
                cuts['6']['models']['V'][key]=0
                with self.assertRaises(ValueError):
                    report.calibration(self.rows,cuts)
        original=deepcopy(self.orig)
        original['brainlat']['contrasts']['B-A']['auroc']['estimate']+=.001
        with self.assertRaises(ValueError):
            report.confirm(self.summary,original)

    def test_changed_pair_counts(self):
        for key in ('ties','pairs'):
            with self.subTest(measure=key):
                altered=deepcopy(self.orig)
                altered['CLB']['detail']['E']['all_pairs'][key]+=1
                with self.assertRaises(ValueError):
                    report.confirm(self.summary,altered)

    def test_changed_roster_or_rejection(self):
        for mode in range(5):
            with self.subTest(mode=mode):
                rows,cases=deepcopy((self.rows,self.cases))
                if mode==0:rows[-1]['stage']='intake'
                if mode==1:cases['COB']['models']['P1']['raw'][0]=np.nan
                if mode==2:cases['CLB']['models']['A']['raw'][0]=.3
                if mode==3:cases['CLB']['ids'].reverse()
                if mode==4:cases['CLB']['y'][0]=1
                with self.assertRaises(ValueError):
                    report.evaluate(rows,cases,self.cuts)
