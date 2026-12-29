"""Artificial repeat visits and missing scans for the L1 secondary checks."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest
import numpy as np
from scipy.special import expit

from cortex.study import center_replay_check as c, center_stress as s, center_technical as tech
from cortex.study.prepare import require


def policy(missing=False):
    return {k:dict(slope=.8,offset=-.17,threshold=None if missing else .47,balanced=.57)
            for k in 'ABEV'}


def score(z,spec):
    p = float(expit(z*spec['slope']+spec['offset']))
    return dict(p=p,raw=float(z),call=None if spec['threshold'] is None else bool(p>=spec['threshold']))


def stress_case(n=32,missing=False):
    rules = policy(missing)
    rows = []
    for i in range(n):
        row = dict(i=i,y=int(i%3!=0),scores={})
        for j,key in enumerate(c.VIEWS):
            row['scores'][key] = {}
            if j and i in (j,5):
                continue
            for h,k in enumerate('ABEV'):
                v = ((i+h)%7-3)/2.
                z = v+(i%4-1)*j*(h+1)*.07
                row['scores'][key][k] = score(z,rules[k])
        rows.append(row)
    return rows,rules


def mci_case(missing=False):
    rules = policy(missing)
    rows = []
    for i in range(15):
        r = dict(source='one' if i<5 else 'two',accepted=i not in (2,7))
        if r['accepted']:
            r['scores'] = {k:score((i+j)%9/5.-.5,rules[k]) for j,k in enumerate('ABEV')}
            r['maps'] = {k:dict(parity=1.e-8,positive=i%4!=1,top=i%4!=1) for k in 'EV'}
            r['agreement'] = dict(rank=i/21.-.2,dice=.05*i if i%4!=1 else None)
        rows.append(r)
    return rows,rules


def repeated(mode,missing=False,n=12):
    rules = policy(missing)
    rows = []
    groups = {} if mode=='motion' else dict(across={},within={})
    rng = np.random.default_rng(735)
    for i in range(n):
        if mode=='motion':
            keys = [dict(condition=k) for j,k in enumerate(c.SCANS)
                    if not (j>0 and i==j)]
        else:
            keys = [dict(condition='repeat',run=1,scanner=z) for z in [4,7,3,6,5,2]]
            groups['across'][i] = list(range(len(rows),len(rows)+6))
            if i%2==0:
                groups['within'][i] = [len(rows)+1]+list(range(len(rows)+6,len(rows)+11))
                keys.extend(dict(condition='repeat',run=j,scanner=7) for j in range(2,7))
        for j,key in enumerate(keys):
            row = dict(person=i,**key)
            if not (i==3 or (i==4 and j==0) or (i==6 and j==1) or (i==7 and j>=1)):
                values = {k:score(rng.normal(),rules[k]) for k in 'EV'}
                row.update(scores=values,error=1.e-8)
            rows.append(row)
    return rows,rules,groups or None


class Replays(unittest.TestCase):
    def test_membership_and_fixed_original_logit(self):
        rows,rules = stress_case()
        src,pairs,prior = [],[],[]
        for row in rows:
            i = row['i']
            src.append(dict(i=i,accepted=True,origin=dict(center='Besga',index=i+10,y=row['y'])))
            raw = {}
            for k,z in row['scores']['original'].items():
                raw[k] = [z['raw']]*3
                z['raw'],z['p'] = c.a.scores(raw[k],rules[k])
            prior.append({'6':raw})
            for v in c.VIEWS[1:]:
                pairs.append(dict(i=i+10,view=v,accepted=bool(row['scores'][v])))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            f = root/'p2/assessment/index.json'
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps(dict(rows=pairs)))
            c.check_original(root,rows,src,prior,rules)
            prior[0]['6']['B'][1] += .5
            with self.assertRaisesRegex(ValueError,'score'):
                c.check_original(root,rows,src,prior,rules)

    def test_all_motion_indices_including_missing_images(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            f = root/'motion-scores/index.json'
            f.parent.mkdir()
            cohort,obs,measurements = [],[],[]
            for i in range(148):
                for k in c.SCANS:
                    if k==c.SCANS[2] and i<8:
                        continue
                    j = len(obs)
                    cohort.append(dict(participant=i+10,condition=k,digest=str(j)))
                    measurements.append(dict(explained=False,digest=str(j)))
                    obs.append(dict(person=i,condition=k))
            f.write_text(json.dumps(dict(rows=measurements)))
            with patch.object(c.quality_holdout,'audit',return_value=cohort):
                c.check_volunteers(root,obs,'motion')
                obs[-1]['scores'] = {}
                with self.assertRaisesRegex(ValueError,'Motion'):
                    c.check_volunteers(root,obs,'motion')

    def test_repeated_visit_linkage(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            f = root/'harmony-tensors/index.json'
            f.parent.mkdir()
            scans,records = [],[]
            for i in range(20):
                for scanner in range(6):
                    for j in range(6 if i<9 and scanner==2 else 1):
                        info = dict(run=j+1,scanner=scanner)
                        scans.append(dict(**info,participant=100-i,accepted=False))
                        records.append(dict(**info,person=i,condition='repeat'))
            f.write_text(json.dumps(dict(scans=scans)))
            c.check_volunteers(root,records,'harmony')
            records[-1]['scanner'] += 1
            with self.assertRaisesRegex(ValueError,'Scanner'):
                c.check_volunteers(root,records,'harmony')

    def test_stress_missing_conditions_and_absent_cutoffs(self):
        for missing in [True,False]:
            rows,rules = stress_case(missing=missing)
            doc = s.stress_summary(rows,rules,30)
            with self.subTest(missing=missing):
                v = c.stress(rows,doc,rules,30)
                self.assertEqual(v,dict(people=32,views=96,supported=90,summaries=90))
                self.assertEqual(doc['analysis']['E']['mean']['drift']['n'],28)
                self.assertEqual(doc['analysis']['V']['mean']['flip']['n'],0 if missing else 28)

    def test_stress_decision_and_complete_pairs(self):
        rows,rules = stress_case()
        doc = s.stress_summary(rows,rules,43)
        a = deepcopy(doc)
        a['analysis']['B']['conditions']['motion']['threshold']['tp'] += 1
        with self.assertRaisesRegex(ValueError,'Confusion'):
            c.stress(rows,a,rules,43)
        doc['analysis']['A']['mean']['drift']['n'] += 1
        with self.assertRaisesRegex(ValueError,'Availability'):
            c.stress(rows,doc,rules,43)

    def test_original_reference_used_for_each_stress_pair(self):
        rows,rules = stress_case()
        doc = s.stress_summary(rows,rules,17)
        doc['contrasts']['B-A']['raw_drift']['ci'][1] += .05
        with self.assertRaisesRegex(ValueError,'mismatch'):
            c.stress(rows,doc,rules,17)

    def test_mci_descriptive_with_incomplete_maps(self):
        for flag in (False,True):
            rows,rules = mci_case(flag)
            doc = s.descriptive(rows,rules,19)
            with self.subTest(missing=flag):
                self.assertEqual(c.mci(rows,doc,rules,19),dict(people=15,supported=13,summaries=4))
                self.assertEqual(doc['maps']['dice']['n'],9)

    def test_no_outcome_in_secondary_series(self):
        rows,rules = mci_case()
        doc = s.descriptive(rows,rules,20)
        for key in ('y','diagnosis','label'):
            bad = deepcopy(rows)
            bad[2][key] = 0
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'Unpermitted'):
                c.mci(bad,doc,rules,20)

    def test_mci_no_usable_scans_or_one(self):
        rows,rules = mci_case()
        for subset in ([rows[2]],[rows[2],rows[3]]):
            doc = s.descriptive(subset,rules,12)
            self.assertEqual(c.mci(subset,doc,rules,12)['supported'],len(subset)-1)
            self.assertIsNone(doc['paired']['B-A']['ci'])

    def test_fabricated_mci_cutoff_and_altered_denominator(self):
        rows,rules = mci_case(True)
        doc = s.descriptive(rows,rules,13)
        doc['models']['E']['decisions'] = {}
        with self.assertRaisesRegex(ValueError,'cutoff'):
            c.mci(rows,doc,rules,13)
        doc = s.descriptive(rows,rules,13)
        doc['maps']['dice']['n'] += 1
        with self.assertRaisesRegex(ValueError,'MCI count'):
            c.mci(rows,doc,rules,13)

    def test_scanners_motion_repeats_and_unscored_pairs(self):
        for mode in ('harmony','motion'):
            for missing in (True,False):
                rows,rules,groups = repeated(mode,missing)
                report = tech.evaluate(rows,mode,groups,91)
                with self.subTest(mode=mode,missing=missing):
                    self.assertEqual(c.technical(rows,report,mode,rules,91)['summaries'],102)

    def test_motion_loss_classes(self):
        rows,rules,_ = repeated('motion')
        report = tech.evaluate(rows,'motion',reps=17)
        for k,bad in [('headmotion1',2),('headmotion2',1)]:
            losses = report['conditions'][k]['losses']
            self.assertEqual(losses,dict(unacquired=1,both_failed=1,standard_failed=1,motion_failed=bad))
        report['conditions']['headmotion2']['losses']['both_failed'] += 1
        with self.assertRaisesRegex(ValueError,'pairing'):
            c.technical(rows,report,'motion',rules,17)

    def test_person_order_and_paired_errors(self):
        rows,rules,groups = repeated('harmony')
        report = tech.evaluate(rows,'harmony',groups,36)
        self.assertEqual(c.technical(rows[::-1],report,'harmony',rules,36)['people'],12)
        report['conditions']['within']['analysis']['contrasts']['V-E']['drift']['ci'][0] += .08
        with self.assertRaisesRegex(ValueError,'mismatch'):
            c.technical(rows,report,'harmony',rules,36)

    def test_degenerate_spread(self):
        rows,rules,_ = repeated('motion',n=6)
        for r in rows:
            if 'scores' in r:
                r['scores']['V'] = score(-.7,rules['V'])
        doc = tech.evaluate(rows,'motion',reps=24)
        self.assertEqual(c.technical(rows,doc,'motion',rules,24)['summaries'],102)
        for v in doc['conditions'].values():
            self.assertIsNone(v['analysis']['models']['V']['relative']['estimate'])

    def test_corrupt_technical_prediction_or_mislabeled_visit(self):
        for m in ('motion','harmony'):
            rows,rules,groups = repeated(m)
            doc = tech.evaluate(rows,m,groups,34)
            rows[0]['scores']['E']['p'] = 1.05
            with self.assertRaisesRegex(ValueError,'calibration'):
                c.technical(rows,doc,m,rules,34)
            rows[0]['condition'] = 'unknown'
            with self.assertRaises(ValueError):
                c.grouped(rows,'headmotion1' if m=='motion' else 'across')


if __name__=='__main__':
    rows,rules = stress_case(missing=True)
    first = c.stress(rows,s.stress_summary(rows,rules),rules)
    data,settings = mci_case(True)
    second = c.mci(data,s.descriptive(data,settings),settings)
    require(first['views']==96 and second['people']==15,'Missing fixtures')
    print('Artificial stress and MCI',first,second)
    for sample,n in [('harmony',20),('motion',148)]:
        r,p,g = repeated(sample,True,n)
        d = c.technical(r,tech.evaluate(r,sample,g),sample,p)
        require(d['summaries']==102 and d['people']==n, 'Check failed')
        print('Artificial pairs',sample,d)
