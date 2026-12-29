"""WHV-L3 artificial centers. No study records or checkpoint access."""
from copy import deepcopy
import unittest

import numpy as np

from cortex.study import local_head as head,local_profiles as fields,center_sampling as groups


def sample(sizes=(16,22,26),seed=281):
    rng=np.random.default_rng(seed)
    records,profiles=[],[]
    for name,n in zip(groups.GROUPS,sizes,strict=True):
        for j in range(n):
            i=len(records)
            y=int(j%2)
            ok=j>0
            row=dict(i=i,accepted=ok,origin=dict(center=name,index=j,y=y,age=55.+j))
            records.append(row)
            x=rng.normal(scale=.03,size=fields.WIDTH)+y*.01
            x[4]=0.
            x[:2]-=.09*y
            profiles.append(x if ok else None)
    return records,profiles


def example():
    rows,data=sample()
    ids=groups.partition(rows,7)
    y,site,age=groups.parameters(rows,ids)
    w=groups.weight(y,site,age,True)
    return np.stack([data[i] for i in ids]),y,site,age,w


class ClassifierTest(unittest.TestCase):
    def test_pairs_and_age_weighting(self):
        _,y,center,age,w=example()
        a,c,q=head.risk_pairs(y,center,age,w)
        value={}
        for i in range(len(y)):
            for j in range(len(y)):
                if center[i]==center[j] and y[i]==1 and y[j]==0:
                    value[i,j]=w[i]*w[j]*(.05+.95*np.exp(-(age[i]-age[j])**2/50.))
        self.assertEqual(len(q),len(value))
        for i,j,s in zip(a,c,q,strict=True):
            denom=sum(v for (p,r),v in value.items() if center[p]==center[i])
            self.assertAlmostEqual(value[i,j]/denom*w[center==center[i]].sum(),s)
        m=head.marginal(len(y),(a,c,q))
        for g in set(center):
            for label in (0,1):
                ix=(y==label)&(center==g)
                self.assertAlmostEqual(m[ix].sum(),w[ix].sum())
        self.assertTrue(0.<groups.effective(m)<=len(w))
        bad=y.copy()
        bad[center==center[0]]=0
        with self.assertRaises(ValueError):
            head.risk_pairs(bad,center,age,w)

    def test_gradient_and_pair_offset(self):
        u,y,site,age,w=example()
        x=np.column_stack((u,np.ones(len(u))))
        penalty=np.r_[head.PENALTY,.01]
        beta=np.linspace(-.2,.9,len(penalty))
        pairs=head.risk_pairs(y,site,age,w)
        for p in (pairs,None):
            params=x,y,w,penalty,p
            val,g=head.cost(beta,*params)
            value,direct=head.direct(beta,*params)
            self.assertAlmostEqual(val,value,places=11)
            np.testing.assert_allclose(g,direct,rtol=0.,atol=1.e-12)
            h=2.e-5
            finite=[(head.cost(beta+r,*params)[0]-head.cost(beta-r,*params)[0])/(2*h)
                    for r in h*np.eye(len(beta))]
            np.testing.assert_allclose(g,finite,rtol=0.,atol=1.e-7)
        def only_pair(b,design):
            args=b,design,y,w,penalty
            return head.cost(*args,pairs)[0]-.5*head.cost(*args,None)[0]-.25*np.sum(penalty*b*b)
        changed=x.copy()
        changed[:,0]+=np.where(site==site[0],10.,-.5)
        self.assertAlmostEqual(only_pair(beta,x),only_pair(beta,changed),places=10)

    def test_separation_and_replay(self):
        rows,points=sample()
        for mask in groups.SPLITS:
            fit=head.fit(rows,points,mask)
            self.assertEqual(set(fit['models']),set(head.METHODS))
            for name,params in fit['models'].items():
                self.assertLess(params['gap'],1.e-8)
                self.assertLess(params['projected'],.0001)
                self.assertLess(params['comparison'],1.e-8)
                self.assertGreaterEqual(min(params['coef'][:5]),0.)
                self.assertEqual(params['spread'][4],.0001)
            other=deepcopy(rows)
            values=deepcopy(points)
            for j,r in enumerate(other):
                if not groups.group_key(r['origin']['center'])&mask:
                    r['origin'].update(y=1-r['origin']['y'],age=95.)
                    values[j]=np.full(61,np.nan)
            self.assertEqual(head.fit(other,values,mask),fit)
            outputs=head.predict(np.stack([x for x in points if x is not None]),fit)
            self.assertTrue(all(np.isfinite(x).all() for x in outputs.values()))

    def test_fit_independent_of_unused_features(self):
        rows,points=sample()
        a=head.fit(rows,points,7)
        varied=[None if x is None else np.r_[x[:37],10.*np.sin(23.*x[37:])] for x in points]
        b=head.fit(rows,varied,7)
        for k in ('Grid','Shape'):
            self.assertEqual(a['models'][k],b['models'][k])
        self.assertNotEqual(a['models']['Signal'],b['models']['Signal'])

    def test_null_input_and_degenerate_columns(self):
        rows,points=sample()
        values=[None if x is None else np.zeros_like(x) for x in points]
        fit=head.fit(rows,values,7)
        for scores in head.predict(np.zeros((2,61)),fit).values():
            np.testing.assert_allclose(scores,0.,atol=1.e-10)
        wrong=deepcopy(fit)
        wrong['models']['Pair']['kind']='Grid'
        with self.assertRaises(ValueError):
            head.predict(np.zeros((2,61)),wrong)

    def test_certificate_and_changed_pair_rule(self):
        x,y,s,a,w=example()
        with self.assertRaises(ValueError):
            head.solve(x,y,w,'Pair',None)
        b=np.array([0.,1.,1.,1.,1.,0.])
        grad=np.array([1.,-.4,.1,0.,2.,-.5])
        # At the first boundary a positive gradient has no feasible descent.
        gap,proj=head.certificate(b,grad,np.ones(6))
        self.assertAlmostEqual(gap,.5*(.16+.01+.25)+1.5)
        self.assertEqual(proj,1.)
        with self.assertRaises(ValueError):
            head.certificate(-b,grad,np.ones(6))
