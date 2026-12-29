"""Synthetic volunteer measurements and artificial 3D arrays only."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.special import expit

from cortex.study import (motion_recheck as verify, motion_report as base,
                          motion_transfer as extra, motion_penalty as penalty,
                          weight_motion as attention, motion_head as head)
from cortex.study import attribution as original


def fabricated(n=10,missing=((0,1),(1,2))):
    modes=('R3','P5','P6')
    rows={m:[] for m in (*modes,'R2')}
    rng=np.random.default_rng(3501)
    for i in range(n):
        for stage,key in enumerate(verify.LEVELS):
            if (i,stage) in missing:
                continue
            x=dict(participant=f'person{i}',condition=key)
            score=float(np.round(rng.uniform(0,1),1))
            grade=int(rng.integers(1,4))
            event='geometry' if (i,stage) in [(2,0),(2,1),(3,2),(4,0)] else (
                'score' if (i,stage)==(5,0) else 'map' if (i,stage)==(6,2) else None)
            z=dict(x,accepted=event!='geometry',scored=event not in ('geometry','score'),
                   grade=grade,explained=event is None)
            if z['scored']:
                z['p']=score
            if z['explained']:
                z.update(parity=0.,positive=False,decile=False)
            else:
                z.update(failure=event)
            rows['R2'].append(z)
            for m in modes:
                v=x.copy()
                values={k:float(rng.normal()) for k in verify.ARMS[m]}
                if event:
                    v['failure']=event
                elif m=='P6':
                    v['outputs']={k:[s,float(expit(s))] for k,s in values.items()}
                else:
                    v['scores']={k:float(expit(s)) for k,s in values.items()}
                rows[m].append(v)
    return rows


def cuts(mode):
    return {k:.4+.02*i for i,k in enumerate(verify.ARMS[mode])}


class Recheck(unittest.TestCase):
    def test_bootstrap_draws_include_ties_and_missing(self):
        for x in ([],[None],[0.],[1.,None,.12,1.,.05],[0.,0.],[False,True,False]*26):
            with self.subTest(n=len(x)):
                verify.same(original.summary(x),verify.summary(x))
        with self.assertRaises(ValueError):
            verify.summary([1.,np.nan])
        for x in [0,149]:
            with self.assertRaises(ValueError):
                verify.multiplicities(x,1,5)

    def test_comparisons_fail_closed(self):
        for actual,expected in ((False,0),(True,1.),(0,False),(None,0.),(np.inf,np.inf),([0],[0,1]),
                                ({'k':.1},{'k':.1,'j':2}),(.5,.5+1.e-9),('a','b')):
            with self.subTest(expected=expected):
                with self.assertRaises(ValueError):
                    verify.same(actual,expected)

    def test_ranks_and_boundaries(self):
        rng=np.random.default_rng(87361)
        for x in ([1.]*100,[],[1.,0.],[1.,1.,1.,0.]*9,[1.e-12]*9+[0.],[-1.,0.],
                  [0.]*10+[1.],[1.]*9+[0.,0.],list(range(141))):
            a=np.asarray(x,dtype=float)
            b=rng.permutation(a)
            with self.subTest(n=len(a)):
                np.testing.assert_equal(verify.decile(a),original.top(a))
                verify.same(original.agreement(a,b,np.ones_like(a,dtype=bool)),verify.agreement(a,b))
        self.assertEqual(np.flatnonzero(verify.decile(np.r_[0.,np.ones(19)])).tolist(),[1,2])

    def test_alignment(self):
        a=np.arange(256).reshape(8,8,4).astype('f')
        first=dict(signal=a,signed=a-.5,occ=np.ones_like(a),step=1.)
        for v in (1.,0.):
            second=first|dict(occ=np.full_like(a,v))
            with patch.object(base.register,'registration',return_value=base.sitk.Euler3DTransform()):
                observed=verify.alignment(first,second)
                if v==1:
                    verify.same(observed,dict(mask=1.,registered=True,rank=1.,dice=1.))
                else:
                    verify.same(observed,dict(mask=None,failure='overlap'))
        with patch.object(base.register,'registration',side_effect=RuntimeError()):
            self.assertEqual(verify.alignment(first,first),{'failure':'registration'})

    def test_primary_every_metric(self):
        x=fabricated()['R2']
        with patch.object(base.register,'align',side_effect=ValueError('reject')):
            source,records=base.summarize(x,.5,lambda r:None)
        replay=lambda:verify.primary(x,.5,records,lambda a,b:dict(failure='registration'))
        verify.same(source,replay())
        records[-1]['headmotion2']['up']=not records[-1]['headmotion2']['up']
        with self.assertRaises(ValueError):
            replay()

    def test_change_at_boundary_and_missing_view(self):
        for a,b,change in ((.5,.5,0),(.499999999999,.5,1),(.5,.499999999999,-1)):
            v=lambda p:dict(scored=True,p=p,explained=False)
            row=verify.point(v(a),v(b),.5)
            self.assertEqual(row['up'],change==1)
            self.assertEqual(row['down'],change==-1)
            self.assertFalse(verify.point(v(a),None,.5)['paired'])

    def test_reference_links(self):
        rows=fabricated()['R2']
        for invalid in [rows+rows[:1],rows[1:],[dict(rows[0],condition='other')]]:
            with self.assertRaises(ValueError):
                verify.order(invalid)

    def test_all_experiments(self):
        groups=fabricated()
        for method,fn in (('R3',extra.matched),('P5',attention.matched),('P6',penalty.compare)):
            for level in verify.LEVELS[1:]:
                for x in (groups[method], [dict(participant='sample',condition=k,failure='rejected')
                                           for k in verify.LEVELS]):
                    with self.subTest(mode=method,level=level,n=len(x)):
                        t=cuts(method)
                        verify.same(fn(x,t,level),verify.supplemental(x,t,level,method))

    def test_constant_logit_and_sparse_pairs(self):
        for logits in ((0.,),(.3,)*5,(.3,.3,.2),(.3,.3,.2,.9,.9)):
            rows=[dict(participant=i,condition=k,outputs={arm:[z,.52] for arm in 'PQR'})
                  for i,z in enumerate(logits) for k in verify.LEVELS]
            t=cuts('P6')
            level=verify.LEVELS[-1]
            actual=verify.supplemental(rows,t,level,'P6',250)
            verify.same(penalty.compare(rows,t,level,250),actual)
            if len(set(logits))==1:
                self.assertIsNone(actual['models']['R']['ratio']['estimate'])
                self.assertEqual(actual['models']['R']['ratio']['undefined'],250)

    def test_recheck_each_score_required(self):
        mode='P5'
        a=fabricated()[mode]
        wrong=[dict(a[-1],scores=d) for d in ({'M':.27},{'M':.3,'O':float('nan')},{'M':-.1,'O':1.})]
        wrong.append(dict(a[-1],failure='wrong'))
        for row in wrong:
            with self.assertRaises(ValueError):
                verify.supplemental(a[:-1]+[row],cuts(mode),verify.LEVELS[2],mode)

    def test_separate_region_formula(self):
        rng=np.random.default_rng(61)
        x=rng.random((10,64,64,64),dtype='f')
        x[2:]*=x[1]/8
        fit=dict(arm='P',coefficients=rng.random(5),centre=rng.uniform(-.2,.2,5),
                 spread=rng.uniform(.01,.2,5),intercept=-.2)
        model=dict(fits=dict(final=fit),final=dict(slope=1.54,offset=-.261))
        for case in (x,x*0.8):
            reference=head.predict(fit,head.terms(case)[None])[0][0]
            expected=(reference,expit(1.54*reference-.261))
            verify.same(verify.scalar(case,model),expected)
        x[5:7]=0
        raw,_=verify.scalar(x,model)
        self.assertAlmostEqual(raw,head.predict(fit,head.terms(x)[None])[0][0])
