"""Synthetic agreement and rejection for a separate reporting implementation."""
import copy
import unittest
import numpy as np
from cortex.study import clinical_check as audit, paired_stats as study


class ClinicalCheck(unittest.TestCase):
    def same(self,table,ref):
        for k,v in table.items():
            audit.equal(v,ref[k])

    def test_ties_errors_and_lost_scans(self):
        y=[1,0,1,0,0,1]
        t=[.25,.25,.6,.6,.65,.65]
        for s in ([.25,.25,.4,.6,None,.7],[None]*6,[1,1,None,0,0,0],
                  [1.,None,0,None,None,.5],[0,1,0,1,1,0]):
            self.same(audit.metrics(y,s,t),study.details(y,s,t))
        for bad in ([.5]*5,[.5]*5+[np.nan],[1.05]*6):
            with self.assertRaises(ValueError):
                audit.metrics(y,bad,t)

    def test_inverted_exact_intervals(self):
        for n in range(1,23):
            for k in range(n+1):
                s=[1,0]+[int(i<k) for i in range(n)]
                report=audit.metrics([0,0]+[1]*n,s,[.5]*len(s))
                audit.equal(report['sensitivity_ci'],study.stats.exact(k,n))

    def test_resample_multiplicities(self):
        y=[0,1,0,1,1,0,1]
        samples=audit.bootstrap(y)
        groups=study.draws(y)
        self.assertEqual(samples.shape,(10000,len(y)))
        v=np.arange(len(y))/len(y)
        for balanced in (True,False):
            self.same(audit.estimates(v,samples,y,balanced),study.summarize(v,groups,balanced))
        for n in (0,1,2,6):
            partial=v.copy()
            partial[n:]=np.nan
            self.same(audit.estimates(partial,samples,y,False),study.summarize(partial,groups))
        with self.assertRaises(ValueError):
            audit.estimates(partial,samples,y,True)

    def test_audit_contrasts(self):
        y=[0,1,0,1,1,0,1]
        rng=np.random.default_rng(53210)
        arrays={k:rng.random((7,4)).tolist() for k in 'EF'}
        for a in arrays:
            arrays[a][1][3]=None
        people=[{level:({a:arr[i][j] for a,arr in arrays.items()}
                        if (i,j)!=(1,3) else dict(failure='synthetic'))
                 for j,level in enumerate(audit.LEVELS)} for i in range(7)]
        cut={'E':[.51]*7,'F':[.58]*7}
        original=study.stressed(y,arrays,cut,audit.LEVELS)
        self.assertEqual(audit.paired(y,people,cut,original),(8,5))
        report=dict(arms=original['arms'],differences={'F_E':original['difference']})
        self.assertEqual(audit.paired(y,people,cut,report),(8,5))
        for key in ('single','interval','count','missing'):
            changed=copy.deepcopy(report)
            if key=='single':
                changed['differences']['F_E']['absolute']['mean']+=.001
            elif key=='interval':
                changed['differences']['F_E']['absolute']['ci'][1]-=.005
            elif key=='count':
                changed['arms']['E']['views']['motion']['fp']+=1
            else:
                changed['arms']['F']['views'].pop('resolution')
            with self.assertRaises(ValueError):
                audit.paired(y,people,cut,changed)
