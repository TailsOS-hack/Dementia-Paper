"""Synthetic paired technical evaluations, without diagnostic labels."""
import copy
import json
import unittest

import numpy as np
from scipy.special import expit

from cortex.study import center_technical as comparison


def result(z):
    return dict(raw=float(z),p=float(expit(z)),call=bool(z>=0))


def motion(n=10):
    records=[]
    for i in range(n):
        for j,kind in enumerate(comparison.CONDITIONS):
            base=.25*(i-n//2)
            records.append(dict(person=i,condition=kind,error=0.,
                                scores=dict(E=result(base+.2*j),V=result(2*base+.4*j))))
    return records


def series(n=4,within=False):
    records=[]
    groups={}
    for i in range(n):
        ids=[]
        for j in range(6):
            ids.append(len(records))
            z=2*i+j*.5
            records.append(dict(person=i,scanner='common' if within else str(j),
                                run=j+1 if within else 1,scores=dict(E=result(z),V=result(.5*z)),
                                error=0.))
        groups[i]=ids
    return records,groups


class PairedTechnical(unittest.TestCase):
    def test_raw_shift_uses_person_average_and_resampled_denominator(self):
        data=motion()
        counts,matched=comparison.motion_pairs(data,'headmotion2')
        self.assertEqual(counts['contributing'],10)
        q=comparison.summarize(matched,27,100)
        self.assertAlmostEqual(q['models']['V']['raw_drift']['estimate'],.8)
        self.assertAlmostEqual(q['models']['E']['raw_drift']['estimate'],.4)
        self.assertAlmostEqual(q['contrasts']['V-E']['relative']['estimate'],0.)
        self.assertAlmostEqual(q['contrasts']['V-E']['relative']['ci'][0],0.)
        nums=np.array([v['E']['raw_ref'] for v in matched])
        ids=comparison.bootstrap(10,27,100)
        direct=np.asarray([.4/np.std(nums[g],ddof=1) for g in ids])
        np.testing.assert_allclose(q['models']['E']['relative']['ci'],
                                   np.quantile(direct[1:],[.025,.975]))
        self.assertEqual(q['models']['V']['flip']['estimate'],.1)

    def test_both_failed_missing_and_unscored(self):
        rows=motion()
        for i in (0,1,3,7):
            del rows[i]['scores']
        rows.pop(10)
        result=comparison.evaluate(rows,'motion',reps=60)
        q=result['conditions']['headmotion1']
        self.assertEqual(q['people'],10)
        self.assertEqual(q['contributing'],6)
        self.assertEqual(q['pairs'],6)
        self.assertEqual(q['losses'],dict(both_failed=1,standard_failed=1,motion_failed=1,unacquired=1))
        self.assertEqual(result['scored'],25)
        self.assertEqual(result['acquired'],29)
        self.assertEqual(result['failed'],4)
        json.dumps(result,allow_nan=False)

    def test_scanner_all_pairs_one_person_one_average(self):
        records,groups=series()
        for i in range(4):
            del records[i]['scores']
        flow,obs=comparison.scanner_pairs(records,groups)
        self.assertEqual(flow['pairs'],46)
        self.assertEqual(flow['people'],4)
        self.assertAlmostEqual(obs[0]['E']['raw_drift'],.5)
        expected=.5*np.mean([b-a for a in range(6) for b in range(a+1,6)])
        self.assertAlmostEqual(obs[1]['E']['raw_drift'],expected)
        q=comparison.summarize(obs,1,80)
        self.assertAlmostEqual(q['models']['E']['raw_drift']['estimate'],(.5+3*expected)/4.)
        self.assertAlmostEqual(obs[0]['E']['normalizer'],2.25)
        reverse={key:ids[::-1] for key,ids in groups.items()}
        self.assertEqual((flow,obs),comparison.scanner_pairs(records,reverse))

    def test_within_scanner_requires_order_and_reference_for_ratio(self):
        records,g=series(within=True)
        records[0].pop('scores')
        flow,v=comparison.scanner_pairs(records,g,within=True)
        q=comparison.summarize(v,2,100)
        self.assertEqual(flow['pairs'],55)
        self.assertIsNone(q['models']['E']['relative']['estimate'])
        self.assertIsNotNone(q['models']['E']['raw_drift']['estimate'])
        with self.assertRaises(ValueError):
            comparison.scanner_pairs(records,g)
        g[0].reverse()
        with self.assertRaises(ValueError):
            comparison.scanner_pairs(records,g,True)

    def test_duplicates_and_unmatched_predictions(self):
        r=motion()
        with self.assertRaises(ValueError):
            comparison.motion_pairs(r+[r[1]],'headmotion1')
        with self.assertRaises(ValueError):
            comparison.motion_pairs(r[1:],'headmotion2')
        del r[0]['scores']['V']
        with self.assertRaises(ValueError):
            comparison.motion_pairs(r,'headmotion2')
        with self.assertRaises(ValueError):
            comparison.evaluate(motion(),'other')

    def test_collapse_and_missing_calibration_cannot_report_stability_ratio(self):
        r=motion()
        for row in r:
            row['scores']['V']=dict(raw=1.,p=None,call=None)
        result=comparison.evaluate(r,'motion',reps=120)
        v=result['conditions']['headmotion2']['analysis']['models']['V']
        self.assertIsNone(v['relative']['estimate'])
        self.assertIsNone(v['score_ref']['estimate'])
        self.assertIsNone(v['flip']['estimate'])
        self.assertEqual(v['reference_sd']['estimate'],0.)
        self.assertEqual(v['raw_drift']['estimate'],0.)
        json.dumps(result,allow_nan=False)

    def test_invariance_under_reordering_people(self):
        data=motion()
        a=comparison.evaluate(data,'motion',reps=80)
        b=comparison.evaluate(list(reversed(data)),'motion',reps=80)
        self.assertEqual(a,b)
        changed=copy.deepcopy(data)
        changed[3]['scores']['E']['p']=None
        with self.assertRaises(ValueError):
            comparison.evaluate(changed,'motion',reps=20)

    def test_no_pairs_is_recorded(self):
        r=motion()
        for row in r:
            del row['scores']
        out=comparison.evaluate(r,'motion',reps=100)
        self.assertIsNone(out['conditions']['headmotion1']['analysis'])
        self.assertEqual(out['conditions']['headmotion2']['contributing'],0)
        json.dumps(out,allow_nan=False)
