"""L12 aggregate regressions using artificial shapes, including paired missing fields."""
from copy import deepcopy
from math import comb
from unittest import TestCase

import numpy as np

from cortex.study import coverage_control as second, coverage_replay as trial
from cortex.study import coverage_experiment as exp, coverage_summary as report, coverage_recheck as verify


def source():
    labels = np.zeros((22,23,24),np.uint8)
    labels[3:-3,4:-4,3:-4] = 2
    labels[6:-7,6:-7,6:-7] = 3
    raw = np.random.default_rng(120096).normal(size=labels.shape).astype('f')
    return raw, labels


def make(i, axis, mode, change=None):
    raw, clean = source()
    x, _, old, kept, detail, region, face = exp.inspect(raw,clean,i,axis,mode)
    measured = old.copy()
    if change=='missing':
        measured = None
        state = dict(outcome='intensity',metrics=None)
    else:
        if change=='shift':
            measured[measured==3] = 2
            measured[-2,-2,-2] = 3
        elif change=='empty':
            measured.fill(0)
        elif change=='constant':
            x.fill(0)
            raw.fill(0)
        obs = trial.observed(x,old,kept,detail,measured)
        outcome = 'size' if change=='empty' else ('margin' if obs['alert'] else 'prepared')
        state = dict(outcome=outcome,metrics=obs)
    alternate = second.audit(x,old,measured,region,face,state)
    record = dict(output=state,proof=alternate,geometry=detail,shape=list(x.shape),
                  input=trial.fingerprint(x),retained=trial.fingerprint(x[region]))
    return record,raw,clean,face


def rows_for_study(mixed=False):
    first,independent = [],[]
    for i in range(32):
        records = []
        for axis,mode in exp.CONDITIONS:
            choice = None
            if mixed and mode!='clean':
                if i%4==0 and mode=='padded':
                    choice = 'missing'
                elif i%4==1 and mode=='short':
                    choice = 'shift'
            r,raw,clean,face = make(i,axis,mode,choice)
            records.append(r)
            first.append(report.inspect(i,r))
            independent.append(verify.challenge(r,raw,clean,i,face,mode=='padded'))
        for k in range(3):
            report.check_pair(records[0],records[k*2+1],records[k*2+2],k)
    return first,independent


class Checks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a,cls.b = rows_for_study(mixed=True)

    def test_all_paired_effects(self):
        original,control = rows_for_study()
        summary = report.summarize(original)
        self.assertGreater(verify.check_tree(verify.recheck(control),summary),900)
        self.assertEqual(summary['effect'],dict(n=32,positive=32,negative=0,tied=0,difference=1.,ci=[1.,1.]))
        self.assertEqual(summary['clean']['candidate'],0)
        for name,v in summary['groups'].items():
            n = 96 if name=='all' else 16
            self.assertEqual(v['pairs'],dict(both=0,neither=0,short_only=0,padded_only=n))
            self.assertEqual(v['padded']['fixed'],0)
            self.assertEqual(v['short']['fixed'],n)
            self.assertEqual(v['padded']['flagged_prepared'],n)

    def test_missing_masks_do_not_remove_people(self):
        measured = report.summarize(self.a)
        expected = verify.recheck(self.b)
        self.assertGreater(verify.check_tree(expected,measured),900)
        a = measured['groups']['all']['padded']
        self.assertEqual(a['people'],32)
        self.assertEqual(a['masks'],72)
        self.assertEqual(a['outcome'],{'intensity':24,'prepared':72})
        self.assertEqual(a['any_prepared'],24)
        self.assertEqual(a['any_stopped'],8)
        self.assertEqual(a['measures']['depth']['n'],96)
        self.assertEqual(a['measures']['agreement']['n'],72)
        self.assertEqual(measured['effect']['difference'],.75)
        # Here 24 participants have a difference of one, eight have zero.
        # The specified seeded quantiles agree with the exact binomial values.
        def quantile(p):
            cumulative = 0
            for k in range(33):
                cumulative += comb(32,k)*3**k
                if cumulative>=p*4**32:
                    return k/32
        self.assertEqual(measured['effect']['ci'],[quantile(.025),quantile(.975)])
        measured['groups']['all']['padded']['candidate'] -= 1
        with self.assertRaises(ValueError):
            verify.check_tree(expected,measured)

    def test_sign_and_paired_counts(self):
        a,b = deepcopy(self.a),deepcopy(self.b)
        for row,independent in zip(a,b,strict=True):
            if row['mode']=='clean':
                continue
            pass_test = row['person']<24 if row['mode']=='short' else row['person']>=16
            row['prepared'] = pass_test
            row['reason'] = independent['status'] = 'prepared' if pass_test else 'contrast'
        summary = report.summarize(a)
        verify.check_tree(verify.recheck(b),summary)
        self.assertEqual(summary['effect']['difference'],-.25)
        self.assertEqual(summary['effect']['positive'],8)
        self.assertEqual(summary['effect']['negative'],16)
        self.assertEqual(summary['groups']['all']['pairs'],
                         dict(short_only=48,padded_only=24,both=24,neither=0))

    def test_duplicated_and_incomplete_study(self):
        for method,records in [(report.summarize,self.a),(verify.recheck,self.b)]:
            for altered in (records[:-1],records[:-1]+[records[-2]],records[1:]+[records[7]]):
                with self.subTest(method=method.__name__),self.assertRaises(ValueError):
                    method(altered)

    def test_zero_border_and_padding_foreground(self):
        for change in ['missing','constant','empty','shift']:
            x,raw,old,direction = make(1,2,'padded',change)
            r = report.inspect(1,x)
            v = verify.challenge(x,raw,old,1,direction,True)
            verify.check_tree(verify.check_group([v]),report.grouped([r]))
            if change=='constant':
                self.assertIsNone(r['variable'])
            if change=='shift':
                self.assertEqual(r['padding'],1)
                self.assertLess(r['agreement'],1)
            if change=='empty':
                self.assertEqual(r['dice'],0.)
                self.assertEqual(r['volume_change'],-1.)

    def test_detect_damaged_receipts(self):
        clean = make(1,None,'clean')[0]
        short = make(1,0,'short')[0]
        x,raw,old,direction = make(1,0,'padded')
        for kind in ('triplet','histogram','edge','target','candidate'):
            z = deepcopy(x)
            if kind=='triplet':
                z['retained'] = z['input']
                with self.assertRaises(ValueError):
                    report.check_pair(clean,short,z,0)
            elif kind=='histogram':
                z['proof']['histogram']['0'] -= 1
                z['proof']['histogram']['514'] += 1
            elif kind=='edge':
                z['output']['metrics']['border'][0]['first'] += 1
            elif kind=='candidate':
                z['output']['metrics']['candidate'] = False
                with self.assertRaises(ValueError):
                    report.inspect(1,z)
            else:
                z['geometry']['prior'] = z['geometry']['removed']
                with self.assertRaises(ValueError):
                    report.inspect(1,z)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                verify.challenge(z,raw,old,1,direction,True)
