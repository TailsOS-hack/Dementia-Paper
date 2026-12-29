"""Check the synthetic rehearsal, including failures and a deliberately weaker site."""
import json
from copy import deepcopy
from random import Random
from unittest import TestCase

import numpy as np

from cortex.study import rehearsal as demo


class RehearsalTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans,cls.visits,cls.out=demo.sample()
        cls.selected=demo.roster(cls.scans,cls.visits)
        cls.rows=demo.link(cls.selected,cls.out)
        cls.dev=[r for r in cls.rows if r['partition']=='calibration' and r['group']!='MCI']
        cls.ext=[r for r in cls.rows if r['partition']=='external']
        cls.coef=demo.fit_development(cls.dev)
        cls.converted=demo.calibrate(cls.ext,cls.coef)
        cls.thresholds={a:f['threshold'] for a,f in cls.coef.items()}
        cls.sites={r['site'] for r in cls.ext}
        cls.report=demo.run()

    def test_site_weighting_reverses_naive_pooled_result(self):
        self.assertTrue(self.report['synthetic'])
        for k in ('evaluation_authorized','external_results','clinical_approval'):
            self.assertFalse(self.report[k])
        for key,n,m in [('full',240,12),('narrow',192,8)]:
            r=self.report[key]
            self.assertTrue(r['valid'])
            self.assertEqual(r['paired']['n_eligible'],n)
            self.assertEqual(sum(z['mci']['n'] for z in r['sites'].values()),m)
            self.assertLess(r['paired']['new_minus_old_delta'],0)
            self.assertGreater(r['pooled']['new']-r['pooled']['old'],0)
            self.assertFalse(r['paired']['clinical_approval'])
            self.assertFalse(r['paired']['research_progression_gate']['passed'])
            self.assertEqual(r['paired']['bootstrap']['replicates'],10000)
        v=self.report['full']
        self.assertAlmostEqual(v['paired']['new_minus_old_delta'],-.1)
        self.assertAlmostEqual(v['pooled']['new']-v['pooled']['old'],.1)
        self.assertAlmostEqual(v['paired']['macro_site_balanced_accuracy']['old'],.8)
        self.assertAlmostEqual(v['paired']['macro_site_balanced_accuracy']['new'],.7)
        encoded=json.dumps(self.report,allow_nan=False)
        for token in ['patient_id','-index','-later','pixel_digest','DEMO-a-','DEMO-large-']:
            self.assertNotIn(token,encoded)

    def test_every_failure_stays_in_denominator(self):
        info=self.report['full']['sites']['DEMO-small']['models']['new']
        self.assertEqual(info['coverage']['estimate'],.6)
        for g in ('CN','AD'):
            d=info['confusion'][g]
            self.assertEqual(d['abstained'],4)
            self.assertEqual(d['failed'],4)
            self.assertAlmostEqual(d['accepted_correct']['estimate'],10/12)
            self.assertEqual(d['correct']['estimate'],10/20)
            self.assertEqual(d['correct']['n'],20)
        self.assertEqual(info['accepted']['calibration']['n'],24)

    def test_same_person_same_index_and_timing(self):
        self.assertTrue(all(r['series']==r['person']+'-index' for r in self.selected))
        for k,r in self.report['full']['sites'].items():
            s=self.report['narrow']['sites'][k]
            self.assertEqual(r['mci']['n'],6)
            self.assertEqual(s['mci']['n'],4)
            self.assertEqual(r['mci']['paired_new_minus_old']['n'],4)
            self.assertNotIn('sensitivity',str(r['mci']))
            self.assertNotIn('correct',str(r['mci']))
            self.assertEqual(r['mci']['models']['new']['missing_maps'],1)
        self.assertFalse({r['person'] for r in self.ext}&{r['person'] for r in self.dev})
        rows=deepcopy(self.out)
        Random(312).shuffle(rows)
        self.assertEqual(demo.link(self.selected,rows),self.rows)

    def test_preserve_missing_categories_and_stratum_denominators(self):
        for site,r in self.report['full']['sites'].items():
            self.assertEqual(set(r['groups']),set(demo.AXES))
            self.assertIn('missing',r['groups']['age_band'])
            self.assertIn('missing',r['groups']['education'])
            for axis,group in r['groups'].items():
                for a in demo.ARMS:
                    self.assertEqual(r['binary'],sum(d[a][c]['correct']['n']
                                     for d in group.values() for c in ('CN','AD')))

    def test_window_never_drops_a_missing_institution_or_diagnosis(self):
        for rows in ([],[r for r in self.converted if r['site']=='DEMO-small'],
                     [r for r in self.converted if r['group']!='AD']):
            res=demo.window(rows,self.thresholds,self.sites)
            self.assertIsNone(res['paired'])
            self.assertIsNone(res['pooled'])
            self.assertFalse(res['valid'])
            self.assertTrue(res['empty'])
            self.assertEqual(set(res['sites']),self.sites)
        rep=demo.window([r for r in self.converted if r['group']!='MCI'][:3]+
              [r for r in self.converted if r['site']=='DEMO-small' or r['group']=='AD'
               and r['site']=='DEMO-large'],self.thresholds,self.sites)
        self.assertTrue(rep['sparse'])

    def test_joins_reject_missing_extra_repeated_or_misidentified(self):
        rows=self.out
        for mismatch in [rows[1:],rows+[rows[-1]],rows[:-1]+[rows[0]],
                         [dict(rows[0],series='DEMO-later')]+rows[1:],
                         [dict(rows[0],role='external')]+rows[1:],
                         [dict(rows[0],diagnosis=1)]+rows[1:],
                         [dict(rows[0],site='DEMO-large')]+rows[1:],
                         [dict(rows[0],old_status='failed')]+rows[1:],
                         [dict(rows[0],new_status='ok',new_score=None)]+rows[1:],
                         [dict(rows[0],new_ad_share=.3)]+rows[1:]]:
            with self.assertRaises(ValueError):
                demo.link(self.selected,mismatch)

    def test_refuses_external_or_mci_at_calibration_and_mispaired_arms(self):
        for extra in [self.ext[0],next(r for r in self.rows if r['group']=='MCI')]:
            with self.assertRaises(ValueError):
                demo.fit_development(self.dev+[extra])
        for wrong in [dict(self.coef,old=self.coef['new']),
                      dict(self.coef,old=dict(self.coef['old'],slope=-1)),
                      dict(self.coef,new=dict(self.coef['new'],threshold=2.))]:
            with self.assertRaises(ValueError):
                demo.calibrate(self.ext,wrong)
        with self.assertRaises(ValueError):
            demo.fit_development([dict(r,old_score=.4) for r in self.dev])
        with self.assertRaises(ValueError):
            demo.calibrate(self.ext+[self.dev[-1]],self.coef)

    def test_failed_calibration_rows_count_against_sensitivity_target(self):
        d=deepcopy(self.dev)
        for r in [r for r in d if r['diagnosis']==1][:5]:
            r.update(new_status='failed',new_score=None)
        with self.assertRaises(ValueError):
            demo.fit_development(d)
        with self.assertRaises(ValueError):
            demo.fit_development([dict(r,old_score=1.-r['old_score']) for r in self.dev])

    def test_new_role_cannot_be_assigned_to_an_existing_site(self):
        scans=[dict(self.scans[0],person='bad')]+self.scans[1:]
        with self.assertRaises(ValueError):
            demo.roster(scans,self.visits)
        scans=[dict(self.scans[0],institution='DEMO-small')]+self.scans[1:]
        with self.assertRaises(ValueError):
            demo.roster(scans,self.visits)
        with self.assertRaises(ValueError):
            demo.roster(self.scans*2,self.visits)

    def test_multinomial_interval_matches_participant_sampling(self):
        # Conditional on these four strata. Estimate independently by drawing rows.
        rng=np.random.default_rng(9021)
        averages=np.zeros(40000)
        for site in sorted(self.sites):
            for group in ('AD','CN'):
                sample=[r for r in self.converted if r['site']==site and r['group']==group]
                def hit(r,a):
                    return int(r[a+'_status']=='ok' and
                               ((r[a+'_score']>=self.thresholds[a])==(group=='AD')))
                difference=[hit(r,'new')-hit(r,'old') for r in sample]
                averages+=rng.choice(difference,size=(len(averages),len(sample))).mean(1)/4
        low,high=self.report['full']['paired']['paired95']
        self.assertAlmostEqual(averages.mean(),-.1,places=2)
        self.assertLess(max(abs(np.quantile(averages,[.025,.975])-[low,high])),.012)
