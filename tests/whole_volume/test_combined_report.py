"""WHV-L7. Check denominators, paired analyses and missing decisions."""
from copy import deepcopy
from fractions import Fraction
import json
import unittest

import numpy as np
from cortex.study import combined_report as cr, combined_training as ct
from test_combined_fit import sample


def synthetic(large=False):
    rows,raw,_=sample(large)
    rng=np.random.default_rng(19913)
    features=[rng.normal(scale=.01,size=61)+.004*r['origin']['y'] if r['accepted'] else None
              for r in rows]
    p=ct.local.train_all(rows,features)
    run=(dict(calibrations=ct.base.compute(rows,raw)),raw)
    models=ct.fit_all(rows,run,p['raw'])
    return rows,run,p,models


class Rates(unittest.TestCase):
    def setUp(self):
        self.y=np.array([0,1,1,0,0,1,1])
        self.x=np.array([-.1,.5,np.nan,np.nan,.4,-.2,0.])
        self.draws=cr.stats.counts(self.y,209,97)

    def test_equal_counts_and_boundary(self):
        row,counts=cr.classify(self.y,self.x,0.,self.draws,24)
        self.assertEqual([row[x] for x in ('tp','fn','ad_failures','tn','fp','cn_failures')],
                         [2,1,1,1,1,1])
        self.assertEqual(row['balanced_accuracy'],float(Fraction(5,12)))
        for j,draw in enumerate(self.draws):
            idx=np.repeat(np.arange(7),draw)
            z=self.x[idx]
            targets=self.y[idx]
            ad=Fraction(sum(int(v>=0.) for v in z[targets==1]),4)
            cn=Fraction(sum(int(v<0.) for v in z[targets==0]),3)
            self.assertEqual(int(counts['least_class'][j]),min(ad,cn)*24)
            self.assertEqual(int(counts['balanced_accuracy'][j]),(ad+cn)*12)

    def test_mask_and_collapse(self):
        for x in (np.zeros(7),-np.ones(7),np.full(7,np.nan)):
            row,c=cr.classify(self.y,x,0.,self.draws,24)
            self.assertTrue(row['collapsed'])
            self.assertTrue(np.all(c['least_class']==0))
        x=np.ones_like(self.x)*-1.e-21
        row,_=cr.classify(self.y,x,0.,self.draws,24)
        self.assertEqual(row['tn'],3)
        self.assertEqual(row['tp'],0)

    def test_reject_wrong_scale_draws_and_cutoff(self):
        for arg in (dict(scale=12),dict(values=[np.inf]*7),dict(draws=self.draws[0]),
                    dict(threshold=np.nan),dict(draws=self.draws*0),
                    dict(draws=self.draws.astype(float)),dict(draws=np.roll(self.draws,2,axis=1))):
            with self.assertRaises(ValueError):
                cr.classify(**dict(dict(y=self.y,values=self.x,threshold=0.,draws=self.draws,
                                        scale=24),**arg))

    def test_omit_one_effect(self):
        z=np.zeros((6,5))
        z[:,2]=[-1.,-1.,1.,1.,-1.,1.]
        m=ct.fit.fit(np.tile(z,(4,1)),np.tile([0,1],12),np.repeat([1,2],12),'Equal')
        y=np.array([0,0,0,1,1,1,1,0])
        v=np.full(8,np.nan)
        v[:6]=.4*np.tanh(z[:,2]/2)
        a=cr.components(y,z,m,v)
        self.assertEqual(a['V']['switched'],3)
        self.assertEqual(a['V']['up'],3)
        self.assertEqual(a['V']['sensitivity_change'],.25)
        self.assertEqual(a['V']['specificity_change'],-.5)
        self.assertEqual(a['E']['switched'],0)
        v[0]=0.
        with self.assertRaises(ValueError):
            cr.components(y,z,m,v)


class Omitted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle=synthetic()
        cls.cases=cr.assemble(*cls.bundle)
        cls.summary=cr.aggregate(cls.cases,73)

    def test_check_against_previous_studies(self):
        rows,(params,raw),p,_=self.bundle
        a=cr.clinical.assemble(rows,raw,params['calibrations'])
        b=ct.previous.assemble(rows,p,a)
        prior=cr.stats.compare(a,cr.CENTERS,32)
        other=ct.previous.compare(b,32)
        cr.check_parents(self.summary,prior,other)
        self.assertEqual(self.summary,json.loads(json.dumps(self.summary,allow_nan=False)))
        for table,name in ((prior,'V'),(other,'Pair')):
            detail=table[cr.CENTERS[0]]['detail'][name]
            detail['raw_scored']-=1
            with self.assertRaises(ValueError):
                cr.check_parents(self.summary,prior,other)
            detail['raw_scored']+=1

    def test_primary_is_minimum_of_each_model(self):
        worst={}
        scale=cr.denominator(self.cases)
        for method in ('Equal','Guarded'):
            scores=[]
            for i,key in enumerate(cr.CENTERS):
                c=self.cases[key]
                y=c['y']
                out=c['models'][method]['raw']
                draws=cr.stats.counts(y,72501+i,73)
                result=[]
                for d in draws:
                    a,b=0,0
                    for label,score,count in zip(y,out,d,strict=True):
                        if label==1 and score>=0:a+=int(count)
                        if label==0 and score<0:b+=int(count)
                    result.append((Fraction(a,int(y.sum()))+Fraction(b,int(len(y)-y.sum())))/2)
                self.assertTrue(all((r*scale).denominator==1 for r in result))
                scores.append(result)
            worst[method]=[min(q) for q in zip(*scores,strict=True)]
        diffs=[float(a-b) for a,b in zip(worst['Guarded'],worst['Equal'],strict=True)]
        self.assertEqual(self.summary['primary'],cr.stats.summary(diffs))

    def test_intersection_without_silent_fallback(self):
        c=deepcopy(self.cases)
        k=cr.CENTERS[1]
        for g in c:
            for arm in ('Equal','Guarded'):
                c[g]['models'][arm]['threshold']=.50
        c[k]['models']['Guarded']['threshold']=None
        e=cr.aggregate(c,73)
        self.assertEqual(e['primary'],self.summary['primary'])
        self.assertIn('Equal',e['overall']['threshold']['models'])
        self.assertNotIn('Guarded',e['overall']['threshold']['models'])
        self.assertIsNone(e['groups'][k]['detail']['Guarded']['threshold'])
        for g in c:
            for m in c[g]['models'].values():
                m['threshold']=None
        output=cr.aggregate(c,4)
        self.assertIsNone(output['overall']['threshold'])
        self.assertIn('Guarded',output['overall']['raw']['models'])

    def test_tie_and_constant_rule_do_not_pass(self):
        c=deepcopy(self.cases)
        for group in c.values():
            for arm in ('Guarded','Equal'):
                r=group['models'][arm]
                r['raw'][np.isfinite(r['raw'])]=0.
        b=cr.aggregate(c,24)
        self.assertEqual(b['primary']['ci'],[0.,0.])
        self.assertFalse(b['criterion']['lower_positive'])
        self.assertFalse(b['criterion']['no_collapse'])

    def test_fail_if_one_method_loses_coverage(self):
        c=deepcopy(self.cases)
        r=c[cr.CENTERS[0]]['models']['J']
        r['raw'][0]=r['p'][0]=np.nan
        with self.assertRaises(ValueError):
            cr.aggregate(c,3)

    def test_mismatch_training_fails(self):
        rows,run,p,params=deepcopy(self.bundle)
        params['6']['source'][0][0]=0
        with self.assertRaises(ValueError):
            cr.assemble(rows,run,p,params)
        with self.assertRaises(ValueError):
            cr.denominator({cr.CENTERS[0]:self.cases[cr.CENTERS[0]]})


class IndependentReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cortex.study import combined_audit
        cls.audit=combined_audit
        table=synthetic()
        cls.params=table[-1]
        cls.cases=cr.assemble(*table)
        cls.report=cr.aggregate(cls.cases,42)

    def test_recalculates_and_rejects_edits(self):
        method=self.audit.verify
        priority=method(self.cases,self.params,self.report,42)
        self.assertEqual(priority,all(self.report['criterion'].values()))
        for path in [('groups','Besga','components','Average','B','up'),
                     ('groups','COB','detail','Pair','raw','cn_failures'),
                     ('groups','CLB','detail','J','raw','tp'),
                     ('groups','CLB','scores','models','V','auroc','ci',0),
                     ('continuous','contrasts','Average-Equal','coverage','valid'),
                     ('overall','raw','models','Equal','lowest_group','ci',1),
                     ('primary','estimate'),('criterion','coverage')]:
            with self.subTest(entry=path):
                copy=deepcopy(self.report)
                obj=copy
                for v in path[:-1]:
                    obj=obj[v]
                obj[path[-1]]+=1
                with self.assertRaises(ValueError):
                    method(self.cases,self.params,copy,42)

    def test_ties_and_missing_ranking(self):
        labels=np.array([0,0,0,1,1,1])
        values=np.array([1.,1.,np.nan,1.,3.,np.nan])
        indices=self.audit.sample(labels,2,999)
        ranks=self.audit.ranks(values,indices)
        self.assertAlmostEqual(ranks[0],.75)
        self.assertTrue(np.isnan(ranks).any())
        for row,(a,b) in enumerate(zip(*indices,strict=True)):
            good=[.5*(int(values[x]<values[y])+int(values[x]<=values[y])) for x in a for y in b
                  if np.isfinite(values[x]) and np.isfinite(values[y])]
            if good:
                self.assertAlmostEqual(sum(good)/len(good),ranks[row])
            else:
                self.assertTrue(np.isnan(ranks[row]))

    def test_intervals_exclude_invalid_draws(self):
        rng=np.random.default_rng(41)
        for n in [1,2,22,10000]:
            z=rng.normal(size=n+1)
            for r in [z,z*0,z*np.nan]:
                self.audit.same(cr.stats.summary(r),self.audit.interval(r))
            z[1::3]=np.nan
            self.audit.same(cr.stats.summary(z),self.audit.interval(z))

    def test_reject_boolean_and_partial_reports(self):
        for x,y in ((0,False),([0.,1.],[0.]),({},dict(a=1)),(np.inf,1.),(None,0.)):
            with self.assertRaises(ValueError):
                self.audit.same(x,y)
