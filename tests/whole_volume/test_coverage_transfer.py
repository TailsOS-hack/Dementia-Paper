"""Manufactured arrays only. Exercises the second scanner margin experiment."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from cortex.study import (coverage_transfer as trial,coverage_transfer_check as audit,
                          coverage_transfer_report as report)


def phantom():
    im = np.random.default_rng(281).uniform(0.,100.,(31,33,39)).astype('f')
    mask = np.zeros(im.shape,'u1')
    mask[6:-6,7:-7,8:-8] = 3
    return im,mask


def records():
    rows,events = [],[]
    for person in range(5):
        for face in range(6):
            i = person*6+face
            if i%7==0:
                rows.append(dict(eligible=False,person=person,face=face))
                continue
            one,two = {},{}
            for j,k in enumerate(('clean','zero','noise')):
                yes = (i+j)%3==0
                state = 'prepared' if j==0 or not yes else 'margin'
                flags = dict(outer=state=='margin',variable=bool(j==1 or i%6==0),quiet=i%5!=1)
                if i==2 and k=='noise':
                    state,flags = 'extent',dict.fromkeys(flags)
                one[k] = dict(status=state,flags=flags)
                two[k] = (state,flags)
            events.append(dict(events=two,person=person,face=face))
            rows.append(dict(eligible=True,person=person,face=face,events=one,loss=.013))
    return rows,events


class ScannerCoverage(TestCase):
    def test_first_only_and_prior_exclusion(self):
        data = [dict(participant=p,run=r,scanner=i,digest=str(p)+str(6-i),accepted=i!=1)
                for r in (1,2) for p in ('z','a') for i in range(6)]
        first = trial.roster(data)
        self.assertEqual(len(first),12)
        self.assertEqual(sum(r['eligible'] for r in first),10)
        self.assertEqual(first[0],dict(person=0,index=11,face=0,eligible=True))
        self.assertEqual([v['face'] for v in first],list(range(6))*2)
        data[0]['scanner'] = data[1]['scanner']
        with self.assertRaises(ValueError):
            trial.roster(data)

    def test_native_cuts_padding_and_repeatable_noise(self):
        x,mask = phantom()
        original = x.copy()
        for face in range(6):
            cut = trial.trial.depth(mask,face//2,bool(face%2))
            self.assertEqual(cut,audit.cut(mask,face))
            cfg = dict(index=4+face,cut=cut,face=face)
            for m in ('zero','noise'):
                y = trial.altered(x,cfg,m)
                np.testing.assert_array_equal(y,audit.reconstruct(x,4+face,face,cut['depth'],m))
                self.assertFalse(np.shares_memory(x,y))
                retained = trial.trial.remaining(face//2,bool(face%2),cut['depth'])
                np.testing.assert_array_equal(x[retained],y[retained])
                self.assertEqual((y==0).any(),m=='zero')
                mock = np.zeros_like(mask)
                mock[retained] = mask[retained]
                measures = trial.markers(y,mock,np.eye(4))
                alerts = audit.physical(y,mock,np.eye(4),measures)
                self.assertEqual(alerts,dict(outer=False,variable=m=='zero',quiet=True))
        np.testing.assert_array_equal(original,x)

    def test_physical_area_equal_and_near(self):
        x,_ = phantom()
        for n in (179,180,181):
            labels = np.zeros(x.shape,'u1')
            labels[0].flat[:n] = 2
            result = trial.markers(x,labels,np.eye(4))
            self.assertEqual(result['flags']['outer'],n>=180)
            audit.physical(x,labels,np.eye(4),result)
        labels[0].fill(0)
        labels[0,2:11,5:15] = 2
        m = np.diag([1.,2.,1.,1.])
        self.assertTrue(trial.markers(x,labels,m)['flags']['outer'])
        self.assertFalse(trial.markers(x,labels,np.eye(4))['flags']['outer'])

    def test_oblique_axis_swap_and_tampered_area(self):
        x,labels = phantom()
        x[:5]=0
        c,s = np.cos(.28),np.sin(.28)
        r = np.array([[0.,-s,.8*c,18],[0.,c,.8*s,3],[-1.2,0.,0.,41],[0.,0.,0.,1.]])
        info = trial.markers(x,labels,r)
        audit.physical(x,labels,r,info)
        info['faces'][0]['area'] += .01
        with self.assertRaises(ValueError):
            audit.physical(x,labels,r,info)
        info = trial.markers(x,labels,r)
        info['faces'][1]['tests']['variable']['pixels'] += 1
        with self.assertRaises(ValueError):
            audit.physical(x,labels,r,info)

    def test_missing_estimate(self):
        x,labels = phantom()
        x.fill(2.)
        a = trial.markers(x,labels,np.eye(4))
        self.assertEqual(a['flags'],dict(outer=False,variable=None,quiet=None))
        audit.physical(x,labels,np.eye(4),a)
        with self.assertRaises(ValueError):
            trial.altered(x,dict(index=0,face=1,cut=dict(depth=5)),'noise')

    def test_between_person_analysis(self):
        rows,events = records()
        doc = report.summary(rows,479)
        counts,contrasts = audit.calculate(events,479)
        audit.equal(doc['analysis'],contrasts)
        audit.equal(doc['results'],counts)
        self.assertEqual(doc['original_failed'],5)
        self.assertEqual(counts['noise']['variable']['missing']['scans'],1)
        self.assertEqual(contrasts['variable_minus_quiet']['people'],5)
        corrected = deepcopy(contrasts)
        corrected['variable']['intact']['ci'][1] += .001
        with self.assertRaises(ValueError):
            audit.equal(doc['analysis'],corrected)

    def test_all_constant_missing(self):
        rows,events = records()
        for r in rows:
            if r['eligible']:
                for item in r['events'].values():
                    item['flags'] = dict.fromkeys(trial.RULES)
        doc = report.summary(rows,113)
        self.assertTrue(doc['analysis']['variable']['difference']['constant'])
        self.assertEqual(doc['results']['noise']['quiet']['escaped'],doc['results']['noise']['prepared'])

    def test_protected_mask_and_links(self):
        with TemporaryDirectory() as tmp:
            f,log = trial.paths(Path(tmp),4,'zero')
            _,mask = phantom()
            trial.save_labels(f,mask)
            trial.save_labels(f,mask.copy())
            mask[0]=2
            with self.assertRaises(ValueError):
                trial.save_labels(f,mask)
            log.symlink_to(f)
            with self.assertRaises(ValueError):
                trial.paths(Path(tmp),4,'zero')
