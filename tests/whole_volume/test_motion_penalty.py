"""Manufactured data for motion and descriptive clinical decision logic."""
from math import sqrt
import statistics
import unittest
import numpy as np

from cortex.study import motion_penalty as movement, motion_clinical as clinical
from cortex.study import norm_stats, clinical_check


def simulated(n):
    records=[]
    for i in range(n):
        for j,name in enumerate(movement.CONDITIONS):
            b=i/5.-1.
            d=j*((i%4)+1)/10.
            s={'P':b+d,'Q':b+2*d,'R':b+d*.3}
            records.append(dict(participant=i,condition=name,outputs={
                k:(v,1/(1+np.exp(-v))) for k,v in s.items()}))
    return records


def outcomes():
    y=np.tile([0,1,1],6)
    sample=[]
    cuts={a:[.5]*len(y) for a in 'PQR'}
    for i,label in enumerate(y):
        x=(.2 if not label else .7)+i*.001
        person={}
        for c,level in enumerate(clinical.paired_report.LEVELS):
            person[level]=dict(P=x,Q=x+c*.02,R=x+c*.01)
        sample.append(person)
    return y,sample,cuts


class MotionEvaluation(unittest.TestCase):
    def test_ratio_and_scale_invariance(self):
        a=np.array([[[1.,2.],[2.,3.],[3.,5.],[4.,2.]]])
        p=np.array([[[.2,.3],[.5,.4],[.7,.9],[.8,.4]]])
        u=movement.metric(a,p,.5)
        self.assertAlmostEqual(u['ratio'][0],1.5/sqrt(5/3))
        self.assertEqual(u['flip'][0],.5)
        for c in (5.,1.e-9):
            v=movement.metric(a*c+3*c,p,.5)
            self.assertAlmostEqual(u['ratio'][0],v['ratio'][0])
        with self.assertRaises(ValueError):
            movement.metric(a,p*2,.5)

    def test_constant_and_sparse(self):
        a=np.full((2,7,2),.123)
        self.assertTrue(np.isnan(movement.metric(a,a,.5)['ratio']).all())
        vals=np.r_[.4,np.zeros(94),np.full(6,np.nan)]
        self.assertIsNone(movement.estimate(vals)['ci'])
        vals[-1]=0.
        self.assertEqual(movement.estimate(vals)['ci'],[0.,0.])
        self.assertIsNone(movement.estimate(np.r_[np.nan,np.zeros(100)])['ci'])
        out=movement.compare(simulated(1),dict.fromkeys('PQR',.5),'headmotion2',reps=100)
        self.assertIsNone(out['differences']['R_Q']['ratio']['estimate'])
        self.assertEqual(out['differences']['R_Q']['ratio']['undefined'],100)

    def test_identical_resample_recalculated_directly(self):
        n=23
        rows=simulated(n)
        cuts=dict.fromkeys('PQR',.5)
        out=movement.compare(rows,cuts,'headmotion2',reps=613)
        observed=out['differences']['R_Q']['ratio']
        sets=movement.participants(rows,'headmotion2')[0]
        def ratio(indices,k):
            a=[sets[i][0][k][0] for i in indices]
            b=[sets[i][1][k][0] for i in indices]
            return statistics.mean(abs(w-v) for v,w in zip(a,b,strict=True))/statistics.stdev(a)
        def contrast(ids):
            return ratio(ids,'R')-ratio(ids,'Q')
        random=np.random.default_rng(622110)
        sims=[contrast(ids) for ids in random.integers(n,size=(613,n))]
        self.assertAlmostEqual(observed['estimate'],contrast(range(n)))
        np.testing.assert_allclose(observed['ci'],np.quantile(sims,[.025,.975]),atol=1e-12,rtol=0)
        self.assertEqual(observed['valid'],613)

    def test_visit_accounting(self):
        rows=simulated(12)
        for i in [0,5,6,8]:
            del rows[i]['outputs']
            rows[i]['failure']='withheld'
        rows.pop(11)
        pairs,info=movement.participants(rows,'headmotion2')
        self.assertEqual(len(pairs),8)
        self.assertEqual(info['missing'],dict(missing_standard=1,missing_motion=1,
                                              missing_both=1,no_acquisition=1))
        for changed in (rows+[rows[0]],rows[1:]):
            with self.assertRaises(ValueError):
                movement.participants(changed,'headmotion2')
        rows[0]['outputs']={}
        with self.assertRaises(ValueError):
            movement.participants(rows,'headmotion2')

    def test_clinical_recalculation_and_priority(self):
        y,people,cuts=outcomes()
        r=norm_stats.clinical(y,people,cuts,contrasts=clinical.PAIRS)
        self.assertEqual(clinical_check.paired(y.tolist(),people,cuts,r),(12,15))
        clinical_criteria=clinical.decision_criteria(r)
        self.assertTrue(all(clinical_criteria.values()))
        summary=dict(internal=r,clinical_criteria=clinical_criteria)
        motion=movement.compare(simulated(32),dict.fromkeys('PQR',.5),'headmotion2',reps=500)
        self.assertTrue(movement.priority(summary,motion)['recommend_fresh_test'])
        motion['differences']['R_Q']['ratio']['ci']=None
        self.assertFalse(movement.priority(summary,motion)['recommend_fresh_test'])
        self.assertFalse(movement.priority(summary,dict(differences={}))['recommend_fresh_test'])
        r['arms']['R']['views']['motion']['collapsed']=True
        self.assertFalse(clinical.decision_criteria(r)['both_classes'])

    def test_clinical_failure_and_exact_tie(self):
        y,people,cuts=outcomes()
        people[0]['motion']=dict(failure='QC')
        r=norm_stats.clinical(y,people,cuts,contrasts=clinical.PAIRS)
        self.assertEqual(clinical_check.paired(y.tolist(),people,cuts,r),(12,15))
        self.assertEqual(r['arms']['Q']['views']['motion']['cn_failed'],1)
        r['differences']['R_Q']['stressed_balanced']['mean']=-5e-18
        self.assertTrue(clinical.decision_criteria(r)['stressed_accuracy'])
        r['differences']['R_Q']['stressed_balanced']['mean']=-.01
        with self.assertRaises(ValueError):
            clinical.decision_criteria(r)
