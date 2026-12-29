"""Independent center reconstruction against artificial data, including crossed ties."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import math
import unittest

import numpy as np

from cortex.study import center_audit as check, center_lock as lock
from cortex.study import center_report as clinical, center_statistics as stats


def fixture(sizes=(18,21,24),draws=51):
    rng = np.random.default_rng(1641)
    rows,raw,pilot = [],[],{}
    for j,(g,n) in enumerate(zip(check.GROUPS,sizes,strict=True)):
        for i in range(n):
            ix = len(rows)
            y = int(i%2==0)
            ok = j==0 or i%7 not in (2,3)
            age = 53+(i*11+5*j)%38
            rows.append(dict(i=ix,accepted=ok,origin=dict(center=g,y=y,age=age,
                              vendor='W' if i==0 else 'Z',sex='X' if i%4<2 else 'Y')))
            predictions = {}
            if j and ok:
                pilot[ix] = rng.normal(.7*y,1,3).tolist()
            for mask in (1,2,3,4,5,6):
                if mask&(1<<j):
                    continue
                out = {}
                for k in lock.ALL_KINDS:
                    if not ok and k!='T_all':
                        continue
                    z = round(.6*y+rng.normal(),1)
                    if k=='M':
                        z = .75
                    if k=='Q':
                        z = float(-y)
                    if k in ('T','T_all'):
                        z = age/100.
                    out[k] = [z-.25,z,z+.25] if k in check.NEURAL else [z]
                predictions[str(mask)] = out
            raw.append(predictions)
    calibration = lock.compute(rows,raw)
    data = clinical.assemble(rows,raw,calibration)
    ref = dict(slope=1.6,offset=-.3,threshold=.45,balanced=None)
    for g in check.GROUPS[1:]:
        data[g]['models']['P1'] = clinical.decode([pilot.get(i) for i in data[g]['ids']],ref)
    base = stats.compare(data,check.GROUPS,draws)
    restricted = clinical.age_limit(data)
    payload = dict(results=base,priority=stats.priority(base,check.GROUPS),
                   groups=clinical.validation(data,rows,raw,calibration),
                   ages60to85=stats.compare(restricted,check.GROUPS,draws) if restricted else None)
    return rows,raw,calibration,(ref,pilot),payload,draws


class Calculations(unittest.TestCase):
    def test_threshold_order(self):
        y = np.array([0,1,0,1,1,1])
        for p in product([math.nan,.2,.4,.7],repeat=len(y)):
            self.assertEqual(check.operating(y,p),lock.cutoff(y,p))

    def test_failure_stays_in_rule(self):
        self.assertEqual(check.operating([1,1,0,0],[.7,math.nan,.6,.2]),(None,.7))
        self.assertEqual(check.operating([1,0],[.6,.6]),(None,None))
        with self.assertRaises(ValueError):
            check.operating([1,0],[.7,math.inf])

    def test_bounded_optimum(self):
        self.assertEqual(check.certificate([0.,0.],[0,1],1.,0.),0.)
        self.assertLess(check.certificate([2.,-2.],[0,1],.01,0.),1e-28)
        with self.assertRaises(ValueError):
            check.certificate([.3,.6],[0,1],1.,.7)
        with self.assertRaises(ValueError):
            check.certificate([0.,0.],[0,1],.001,0.)

    def test_precision(self):
        self.assertAlmostEqual(check.precision(np.array([1,1,0]),np.array([.3,.5,.3])),5/6)
        self.assertIsNone(check.precision(np.array([1]),np.array([.3])))

    def test_fractional_draws(self):
        for n in range(2,90):
            v = np.arange(n)**2
            for k in (25,975):
                self.assertAlmostEqual(check.quantile(v,k),np.quantile(v,k/1000),places=10)

    def test_missing_age_pairs(self):
        y = np.array([0,1,0,1])
        age = np.array([61,78,65,82])
        z = np.array([1,1,math.nan,2])
        w = check.weights(y,1943,16)
        v,d = check.ranks(y,age,z,w,True)
        self.assertTrue(np.isnan(v).all())
        self.assertEqual(d['pairs'],0)
        v,d = check.ranks(y,age,z,w,False)
        self.assertEqual((d['pairs'],d['ties'],v[0]),(2,1,.75))

    def test_exact_class_limits(self):
        for n in (11,21,107):
            from cortex.study.statistics import exact
            for k in range(n+1):
                check.endpoint(k,n,exact(k,n))
        with self.assertRaises(ValueError):
            check.endpoint(9,11,[.40,.99])

    def test_full_float_comparison(self):
        p = dict(slope=.678,offset=.33)
        for vec in ([.7,.598,.07],[.9,.4,-1.3],[1.7],[0.,0.,0.]):
            self.assertEqual(check.scores(vec,p),(lock.value(vec),lock.probability(vec,p)))


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = fixture()
        cls.proof = check.audit(*cls.case)

    def test_all_summaries(self):
        self.assertEqual(self.proof['records'],63)
        self.assertEqual(self.proof['secondary']['seed_rankings'],36)
        self.assertGreaterEqual(self.proof['secondary']['suppressed'],3)
        self.assertGreaterEqual(self.proof['secondary']['levels'],2)
        self.assertTrue(self.proof['restricted'])
        self.assertEqual(self.proof['verified_summaries'],2*(20+23+23+20+23)*23)
        self.assertEqual(self.proof['calibration']['verified_fits'],36)

    def test_altered_report(self):
        paths = [
            (['results','Besga','detail','V','zero','ad_failures'],1),
            (['results','COB','detail','E','threshold'],{}),
            (['results','Besga','models','Q','zero_rule_sensitivity','valid'],0),
            (['results','overall','models','B','auroc','estimate'],1.4),
            (['results','brainlat','contrasts','V-P1','brier','ci',1],1.1),
            (['ages60to85','CLB','detail','M','matched','ties'],-1),
            (['priority','external_validation'],True),
            (['groups','COB','seeds','A','mean_sd'],4),
            (['groups','Besga','strata','vendor'],{'groups':{}})]
        for path,replacement in paths:
            with self.subTest(path=path):
                copy = deepcopy(self.case[4])
                d = copy
                for k in path[:-1]:
                    d = d[k]
                d[path[-1]] = replacement
                with self.assertRaises((KeyError,ValueError)):
                    check.audit(*self.case[:4],copy,self.case[5])

    def test_excluded_group(self):
        rows,raw,spec,bench = self.case[:4]
        moved = deepcopy(spec)
        moved['6']['source'][0][0] = 0
        with self.assertRaises(ValueError):
            check.calibration(rows,raw,moved)
        with self.assertRaises(ValueError):
            check.reconstruct(rows,raw,spec,(bench[0],dict(bench[1])|{0:[0.,0.,0.]}))

    def test_threshold_and_parameters(self):
        rows,raw,spec = self.case[:3]
        for key in ('slope','offset','balanced','threshold'):
            with self.subTest(key=key):
                moved = deepcopy(spec)
                moved['5']['models']['B'][key] = .075
                with self.assertRaises(ValueError):
                    check.calibration(rows,raw,moved)

    def test_altered_eligible_set(self):
        rows,raw,spec = self.case[:3]
        scores = deepcopy(raw)
        del scores[0]['2']['E']
        with self.assertRaises(ValueError):
            check.calibration(rows,scores,spec)
