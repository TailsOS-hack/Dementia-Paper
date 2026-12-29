"""All cases are mathematical examples, with no imaging or clinical data."""
import unittest
import math
import itertools
import numpy as np
from scipy.special import expit,logit
from cortex.study import validation_metrics as metrics


class SyntheticScoreTests(unittest.TestCase):
    def test_ties_by_literal_pairs_and_whole_tie_precision(self):
        y=[0,1,0,1,0,1,1]
        for p in itertools.product([.1,.5,.6],repeat=len(y)):
            info=metrics.ranks(y,p)
            neg=[v for v,k in zip(p,y) if not k]
            pos=[v for v,k in zip(p,y) if k]
            auc=sum((v>z)+.5*(v==z) for v in pos for z in neg)/len(pos)/len(neg)
            ap=sum(sum(v>=t for v in pos)/sum(v>=t for v in p) for t in pos)/len(pos)
            self.assertAlmostEqual(info['auroc'],auc)
            self.assertAlmostEqual(info['average_precision'],ap)
        self.assertIsNone(metrics.ranks([1,1],[0.,1.])['auroc'])
        self.assertIsNone(metrics.ranks([],[])['average_precision'])

    def test_no_finite_fit_with_separation_or_one_group(self):
        for y,p,reason in [
            ([0,0,1,1],[.2,.3,.3,.4],'separation'),
            ([1,1,0,0],[.2,.3,.4,.5],'separation'),
            ([0,1],[.5,.5],'constant'),([0],[.1],'one_class'),([],[],'no_accepted_scores')]:
            c=metrics.calibration(y,p)
            self.assertEqual(c['reason'],reason)
            self.assertIsNone(c['slope'])
            self.assertIsNone(c['intercept'])
            self.assertEqual(c['offset'] is None,len(set(y))!=2)

    def test_known_model_recovery_and_offset_equation(self):
        # At score .2, one in four cases is positive. At .6, three in four are positive.
        p=np.repeat([.2,.6],4)
        y=[0,0,0,1,0,1,1,1]
        c=metrics.calibration(y,p)
        slope=(logit(.75)-logit(.25))/(logit(.6)-logit(.2))
        intercept=logit(.25)-slope*logit(.2)
        self.assertIsNone(c['reason'])
        self.assertAlmostEqual(c['slope'],slope,places=6)
        self.assertAlmostEqual(c['intercept'],intercept,places=6)
        self.assertLess(abs(sum(expit(logit(p)+c['offset'])-y)),1e-9)
        self.assertAlmostEqual(c['brier'],sum((s-t)**2 for s,t in zip(p,y))/len(p))
        self.assertAlmostEqual(c['observed_minus_mean'],.1)
        inverse=metrics.calibration([1-t for t in y],p)
        self.assertAlmostEqual(inverse['slope'],-slope,places=6)
        self.assertAlmostEqual(inverse['intercept'],-intercept,places=6)

    def test_edges_in_reliability_curve_and_brier_scores(self):
        p=[0.,.2,.4,.6,.8,1.]
        y=[0,1,0,1,0,1]
        c=metrics.calibration(y,p)
        self.assertEqual([g['observed']['n'] for g in c['bands']],[1,1,1,1,2])
        self.assertEqual(c['bands'][-1]['observed']['count'],1)
        self.assertEqual(c['bands'][-1]['observed']['estimate'],.5)
        self.assertAlmostEqual(c['brier'],.32/1.2)
        self.assertTrue(math.isfinite(c['slope']))
        self.assertTrue(math.isfinite(c['offset']))
        self.assertEqual(metrics.calibration([0,1],[0.,1.])['brier'],0.)
        self.assertEqual(metrics.calibration([0,1],[1.,0.])['brier'],1.)

    def test_invalid_diagnosis_or_score_is_not_silently_converted(self):
        for q in [False,True,'0.6',None,complex(.4,0),np.bool_(True),math.nan,math.inf,-.01,1.1]:
            with self.assertRaises(ValueError):
                metrics.calibration([0,1],[.2,q])
        for k in ['0',False,None,3,-1,0.]:
            with self.assertRaises(ValueError):
                metrics.ranks([k,1],[.2,.4])
        with self.assertRaises(ValueError):
            metrics.ranks([1],[.3,.4])

    def test_status_and_coverage_for_missing_scores(self):
        cohort=[dict(diagnosis=k,old_status=s,old_score=p) for k,s,p in [
                (0,'failed',None),(0,'abstain',None),(1,'ok',.4),(1,'failed',None)]]
        v=metrics.describe(cohort,'old',.4)
        self.assertEqual(v['coverage']['estimate'],.25)
        self.assertIsNone(v['accepted']['auroc'])
        self.assertEqual(v['confusion']['AD']['predicted_ad'],1)
        self.assertEqual(v['confusion']['AD']['correct']['estimate'],.5)
        self.assertEqual(v['confusion']['AD']['accepted_correct']['estimate'],1.)
        self.assertEqual(v['confusion']['CN']['correct']['estimate'],0.)
        self.assertIsNone(v['confusion']['CN']['accepted_correct']['estimate'])
        cohort[0]['old_score']=.1
        with self.assertRaises(ValueError):
            metrics.counts(cohort,'old',.1)

    def test_mci_only_in_correct_groups(self):
        a=dict(group='MCI',old_status='ok',old_score=.5,old_ad_share=None,
               new_status='ok',new_score=.7,new_ad_share=.2)
        b=dict(a,old_status='failed',old_score=None,new_status='abstain',
               new_score=None,new_ad_share=None)
        limits=dict(old=.5,new=.75)
        result=metrics.mci([a,b],limits)
        self.assertEqual(result['paired_new_minus_old']['n'],1)
        self.assertAlmostEqual(result['paired_new_minus_old']['quartiles'][1],.2)
        self.assertEqual(result['models']['new']['above_among_scored']['count'],0)
        self.assertEqual(result['models']['old']['above_among_scored']['count'],1)
        self.assertEqual(result['models']['old']['missing_maps'],1)
        self.assertIsNone(metrics.mci([b],limits)['models']['new']['above_among_scored']['estimate'])
        for wrong in [dict(a,diagnosis=1),dict(a,group='CN'),dict(a,new_score=2.),
                      dict(b,old_ad_share=.2),dict(b,new_status='unknown')]:
            with self.assertRaises(ValueError):
                metrics.mci([wrong],limits)

    def test_count_and_reference_mismatch(self):
        for h,n in [(1,0),(-1,0),(0,-1),(.5,2),(1,1.2),(0,True)]:
            with self.assertRaises(ValueError):
                metrics.fraction(h,n)
        for diagnostic,label in [(False,'CN'),(2,'unknown'),(1,'MCI'),(0,'AD')]:
            item=dict(diagnosis=diagnostic,group=label,old_status='ok',old_score=.4)
            with self.assertRaises(ValueError):
                metrics.counts([item],'old',.5)
        self.assertFalse(metrics.valid_score(10**500))
