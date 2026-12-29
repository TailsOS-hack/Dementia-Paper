"""Manufactured examples only. No scans, source records or classifier runs."""
import copy
from itertools import product
import unittest
import numpy as np

from cortex.study import mind_selection as ms
from cortex.study import mind_stats as stats


def exhaustive(a,b):
    combined=a+b
    n=len(a)
    possible=[]
    for bits in product((0.,1.),repeat=combined.count(None)):
        fill=iter(bits)
        y=[v if v is not None else next(fill) for v in combined]
        possible.append(np.mean(y[:n])-np.mean(y[n:]))
    return [min(possible),max(possible)]


def synthetic():
    rng=np.random.default_rng(4511)
    first=[]
    for i in range(207):
        group='MCI' if i<49 else 'CN'
        p=float(rng.uniform(.1,.9))
        valid=i%3==0
        first.append(dict(group=group,scanner_upgrade=stats.POST,age=str(rng.integers(55,85)),
                          education_years=str(rng.integers(12,20)),sex=rng.choice(['M','F']),
                          pixel=f'array-{i}',digest=f'image-{i}',accepted=valid,
                          arms={'E':dict(p=p)} if valid else {}))
    rows={'strict':first}
    for k,step in [('scanner',2),('aligned',5)]:
        cohort=copy.deepcopy(first)
        for i,r in enumerate(cohort):
            if not r['accepted'] and i%step:
                r.update(accepted=True,arms={'E':dict(p=float(rng.uniform(.1,.9)))})
        rows[k]=cohort
    return rows


def parent(rows):
    out={}
    for k,items in rows.items():
        scores=[[r['arms']['E']['p'] for r in items if r['group']==g and 'E' in r['arms']]
                for g in ms.GROUPS]
        out[k]=dict(adjusted_post=stats.adjusted(items),post=stats.contrast(*scores,reps=50))
    return out


class MissingScores(unittest.TestCase):
    def test_every_binary_completion(self):
        for a,b in product(product((0.,.25,1.,None),repeat=2),repeat=2):
            a,b=list(a),list(b)
            r=ms.unadjusted(a,b)
            np.testing.assert_allclose(r['limits']['1'],exhaustive(a,b),atol=1.e-15)
            if None not in a and None not in b:
                self.assertEqual(r['limits']['0'],r['limits']['1'])
                self.assertEqual(r['first_tie'],0. if sum(a)==sum(b) else None)
            if min(r['available'])==0:
                self.assertIsNone(r['observed'])
                self.assertIsNone(r['first_tie'])
                self.assertEqual(list(r['limits']),['1'])

    def test_exact_first_tie_and_clipping(self):
        a=[.75,None]
        b=[.5,None]
        for x,y in ((a,b),(b,a)):
            self.assertEqual(ms.unadjusted(x,y)['first_tie'],.25)
        self.assertIsNone(ms.unadjusted([1.,1.,None],[0.,0.,None])['first_tie'])
        self.assertEqual(ms.unadjusted([1.,None],[0.,None])['first_tie'],1.)
        # One group can no longer move once its unobserved mean reaches one.
        # A full unit gap is unnecessary when the other group has more missing data.
        r=ms.unadjusted([1.,None,None,None],[.75,None,None,None])
        self.assertAlmostEqual(r['first_tie'],1/6)
        r=ms.unadjusted([1.,None],[.75,None,None,None])
        self.assertAlmostEqual(r['first_tie'],.2)
        r=ms.unadjusted([1.,1.,1.,None],[.5,.5,.5,None])
        self.assertIsNone(r['first_tie'])
        r=ms.unadjusted([1.,None],[.5,.5,.5,None])
        self.assertAlmostEqual(r['first_tie'],.75)
        self.assertEqual(r['limits']['1'],[-.125,.625])

    def test_partial_limits_and_common_unknown_mean(self):
        r=ms.unadjusted([.75,None],[.25,.25,.25,None])
        np.testing.assert_allclose(r['limits']['0.10'],[.425,.575])
        np.testing.assert_allclose(r['common_missing'],[.1875,.4375])
        self.assertEqual(r['limits']['1'],[-.0625,.6875])
        self.assertEqual(r['first_tie'],2/3)
        self.assertEqual(ms.unadjusted([0.,None],[1.,None])['limits']['0.20'],[-1.,-.8])

    def test_invalid_inputs(self):
        for v in (True,{},'1',float('nan'),float('inf'),-1.,1.01):
            with self.assertRaises(ValueError):
                ms.unadjusted([v],[0.])
        with self.assertRaises(ValueError):
            ms.unadjusted([],[0.])
        with self.assertRaises(ValueError):
            ms.limits((0,0),(1,0),1.1)
        with self.assertRaises(ValueError):
            ms.value(dict(group='MCI',accepted=False,arms={'E':dict(p=.4)}))

    def test_direct_regression_over_all_assignments(self):
        rng=np.random.default_rng(7321)
        for _ in range(10):
            x=np.column_stack([np.ones(48),np.arange(48)%2,rng.normal(size=(48,3))])
            y=rng.uniform(size=48).tolist()
            subset=rng.choice(48,size=6,replace=False)
            for i in subset:
                y[i]=None
            check=ms.adjusted_limits(x,y)
            values=[]
            for choice in product([0,1],repeat=len(subset)):
                z=np.array(y,dtype='d')
                z[subset]=choice
                values.append(np.linalg.lstsq(x,z,rcond=None)[0][1])
            self.assertEqual(check['observed'],42)
            self.assertTrue(check['estimable'])
            np.testing.assert_allclose(check['bounds'],[min(values),max(values)],atol=1e-12,rtol=0)

    def test_unavailable_regression(self):
        for m in ([[1.,0.]]*10,[[1.,0.,0.],[1.,1.,1.]]*10,
                  [[1.,0.]]*10+[[1.,1.]]*2,[[1.,0.],[1.,1.]]):
            self.assertFalse(ms.adjusted_limits(m,[None]*len(m))['estimable'])
        with self.assertRaises(ValueError):
            ms.adjusted_limits([[1.,1.],[1.,np.nan]],[.2,.3])
        with self.assertRaises(ValueError):
            ms.adjusted_limits([[1.,1.],[1.,0.]],[.5])

    def test_composition_and_repeated_rows(self):
        self.assertEqual(ms.additions([.25,None,None],[.25,.75,None]),
                         dict(retained=1,added=1,change=.25))
        self.assertEqual(ms.additions([.25,None],[.25,None])['change'],0.)
        for v in ([],[.3],[None]):
            with self.assertRaises(ValueError):
                ms.additions([.25],v)
        rows=synthetic()
        report=ms.analyze(rows,parent(rows))
        self.assertEqual(report['aligned']['intersection']['n'],report['scanner']['intersection']['n'])
        for k in ms.CODES:
            self.assertEqual(report[k]['raw']['total'],[49,158])
            self.assertEqual(report[k]['adjusted']['n'],207)
            self.assertTrue(report[k]['adjusted']['estimable'])
            self.assertNotIn('scores',report[k]['adjusted'])

    def test_exclusion_of_incomplete_covariates(self):
        rows=synthetic()
        for group in rows.values():
            group[2]['age']='89+'
            group[3]['sex']='n/a'
            group[4]['education_years']='Not Provided'
        result=ms.analyze(rows,parent(rows))
        for k in ms.CODES:
            self.assertEqual(result[k]['adjusted']['n'],204)
            self.assertEqual(result[k]['raw']['total'],[49,158])

    def test_drift_in_records_or_parent_comparisons(self):
        data=synthetic()
        prior=parent(data)
        for failure in ('membership','score','post','adjusted','order','duplicate','length','method'):
            rows=copy.deepcopy(data)
            reference=copy.deepcopy(prior)
            if failure=='membership':
                rows['aligned'][1]['group']='CN'
            if failure=='score':
                rows['scanner'][0]['arms']['E']['p']=.001
            if failure=='post':
                reference['aligned']['post']['estimate']+=.01
            if failure=='adjusted':
                reference['strict']['adjusted_post']['estimate']-=.01
            if failure=='order':
                rows['aligned'].reverse()
            if failure=='duplicate':
                rows['strict'][2]=rows['strict'][1]
            if failure=='length':
                rows['scanner'].pop()
            if failure=='method':
                rows.pop('aligned')
            with self.assertRaises(ValueError):
                ms.analyze(rows,reference)
