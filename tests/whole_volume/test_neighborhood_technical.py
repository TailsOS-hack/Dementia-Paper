"""Synthetic paired acquisitions for WHV-L13."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
from scipy.special import expit
import torch

from cortex.study import neighborhood_technical as study


def acquisition(p,mode,change,ok=True,**kwargs):
    r=dict(person=p,condition=mode,**kwargs)
    if ok:
        scores={}
        for j,k in enumerate(study.METHODS):
            a=float((p-5)*.3+change*(1+j)+j*.02)
            scores[k]=dict(raw=a,p=float(expit(a)),call=bool(expit(a)>=.5))
        r.update(scores=scores,error=0.)
    return r


def sample(mode):
    rows=[]
    links=None
    if mode=='harmony':
        links={'across':{},'within':{}}
        for p in range(12):
            first=len(rows)
            links['across'][p]=list(range(first,first+6))
            for i in range(6):
                rows.append(acquisition(p,'repeat',.05*i,p!=0 or i==1,run=1,scanner=str(i)))
            if p%2==0:
                links['within'][p]=[first]+list(range(first+6,first+11))
                for step in range(2,7):
                    rows.append(acquisition(p,'repeat',-.1*step,p!=0 or step==3,run=step,scanner='0'))
    else:
        for p in range(12):
            for i,condition in enumerate(study.original.CONDITIONS):
                if p==0 and i==2:
                    continue
                rows.append(acquisition(p,condition,.05*i,(p,i) not in ((2,0),(4,1))))
    return rows,links


def calculated(mode,reps=90):
    rows,links=sample(mode)
    baseline=study.original.evaluate(study.adapt(rows,'J','E'),mode,links,reps)
    report=study.summarize(rows,mode,links,baseline,reps)
    policy={k:dict(slope=1.,offset=0.,threshold=.5) for k in study.METHODS}
    verified=study.validate(rows,mode,report,policy)
    return report,verified,policy


class Technical(TestCase):
    def test_cutoff_uses_stored_probability_including_roundoff_tie(self):
        rule=dict(slope=1.,offset=0.,threshold=.5)
        item=study.earlier.decision(-1.e-18,rule)
        self.assertLess(item['raw'],0.)
        self.assertEqual(item['p'],.5)
        self.assertTrue(item['call'])
        study.second.verify_prediction(item,rule)
        with self.assertRaises(ValueError):
            study.second.verify_prediction(dict(item,call=False),rule)

    def test_motion_and_rejections(self):
        summary,verified,policy=calculated('motion')
        self.assertEqual(summary['acquired'],35)
        self.assertEqual(summary['failed'],2)
        changed=deepcopy(summary)
        item=changed['conditions']['headmotion2']
        self.assertEqual(item['losses'],dict(unacquired=1,standard_failed=1))
        self.assertLess(item['contrasts']['Near-J']['relative']['estimate'],0.)
        self.assertEqual(verified['Near-E']['people'],12)
        item['contrasts']['Near-J']['relative']['estimate']=.4
        with self.assertRaises(ValueError):
            study.validate(sample('motion')[0],'motion',changed,policy)

    def test_scanner_reuse(self):
        summary,verified,_=calculated('harmony')
        self.assertEqual(summary['conditions']['across']['contributing'],11)
        self.assertEqual(summary['conditions']['within']['contributing'],5)
        self.assertEqual(verified['Near-J']['conditions']['across']['pairs'],165)
        self.assertEqual(set(verified),{a+'-'+b for a,b in study.CONTRASTS})

    def test_both_motion_levels_and_both_repeats_required(self):
        data={}
        for mode in ('motion','harmony'):
            r=calculated(mode,40)[0]
            data[mode]={k:dict(results=deepcopy(r)) for k in ('first','second')}
        args=dict(technical_comparison_required=True,ranking_and_support=True,
                  external_validation=False,replace_application=False)
        status=study.decision(args,data)
        self.assertTrue(status['further_comparison'])
        self.assertFalse(status['replace_application'])
        self.assertFalse(study.decision(dict(args,ranking_and_support=False),data)['further_comparison'])
        for key in ('first','second'):
            for mode,condition in (('motion','headmotion1'),('motion','headmotion2'),('harmony','across')):
                for delta in (None,.0001):
                    tamper=deepcopy(data)
                    case=tamper[mode][key]['results']['conditions'][condition]
                    case['contrasts']['Near-J']['relative']['estimate']=delta
                    self.assertFalse(study.decision(args,tamper)['further_comparison'])

    def test_technical_image_and_empty_channel(self):
        old=torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(2)
        x=np.random.default_rng(101).random((10,64,64,64),dtype='f')
        x[2:]*=x[1]/9
        x[8]=0.
        j=dict(kind='J',mean=[.01]*5,spread=[.1]*5,coef=[1.,2.,3.,4.,5.,.6])
        class Comparison:
            def score(self,source):
                return dict(raw=0.,p=.5,call=True)
        rules={k:dict(slope=1.,offset=0.,threshold=.5) for k in study.METHODS}
        heads={k:[study.lock.nets.Correction().eval().double() for _ in range(3)]
               for k in study.lock.nets.ARMS}
        e=Comparison()
        scores,check=study.scoring(x,j,heads,e,e.score(x),rules)
        self.assertTrue(check['empty'][7])
        self.assertEqual(scores['J'],scores['Labels'])
        self.assertEqual(scores['J'],scores['Near'])
        with self.assertRaises(ValueError):
            study.scoring(x,j,heads,e,dict(raw=1.,p=.5,call=True),rules)
