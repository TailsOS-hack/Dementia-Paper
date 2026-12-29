"""Synthetic G1 development, null intervention, fold isolation and age transport checks."""
from __future__ import annotations
from copy import deepcopy
import unittest
import numpy as np
from scipy.stats import spearmanr
import torch

from cortex import networks
from cortex.study import fit,norm_fit as nf,norm_prepare as prep,norm_score,norm_stats as ns
from cortex.study import paired_fit as base,paired_report,paired_stats


class Reference(unittest.TestCase):
    def sample(self):
        n = 90
        slope = np.array([-.003,-.005,.0035,-.0005,.0005,-.0004,.005,-.0003])
        rows,table = [],[]
        for i in range(n):
            t=40.+i%40
            b=int((i%3)==2)
            who=dict(age=t,gender=('female','male')[b],participant=str(i),digest=str(i))
            z=.05+slope*((t-60)/10.)+.005*b
            rows.append(dict(accepted=True,index=i,source=str(i),fractions=z.tolist(),
                             coverage=dict(brain=3,covered=3,acquired=4)))
            table.append(who)
        return rows,table,slope

    def test_age_reference_and_coverage(self):
        rows,table,want = self.sample()
        rows[0].update(accepted=False,failure='invalid')
        result = prep.estimate(rows,table)
        self.assertEqual(result['n'],89)
        np.testing.assert_allclose(result['decade'],want,atol=1e-13)
        for a,b in ((rows,table[::-1]), (rows[:50],table[:50]),
                    (rows,[dict(r,gender='male') for r in table]),
                    (rows,[dict(r,age=70) for r in table])):
            with self.assertRaises(ValueError):
                prep.estimate(a,b)
        rows[1]['fractions'][2]=float('nan')
        with self.assertRaises(ValueError):
            prep.estimate(rows,table)

    def test_refused_reference_scoring(self):
        with self.assertRaises(ValueError):
            norm_score.get_header(0,'basel',dict(digest='a',age=54),'lock')
        tag=norm_score.get_header(2,'temple',dict(digest='a',age=54),'lock')
        item=dict(tag,accepted=False,failure='missing')
        norm_score.validate(item,tag)
        with self.assertRaises(ValueError):
            norm_score.validate(dict(item,age=53),tag)


class Model(unittest.TestCase):
    def test_constrained_term_and_chain_rule(self):
        model=networks.make_model('E')
        with torch.no_grad():
            model.regional.weight.copy_(torch.arange(8).reshape(1,8))
            model.spread.copy_(torch.full((8,),.125))
        b=torch.linspace(-.01,.012,8)
        value=nf.response(model,b)
        expected=torch.arange(8.)@(b/.125)
        torch.testing.assert_close(value,expected)
        (.25*value**2).backward()
        torch.testing.assert_close(model.regional.weight.grad[0],.5*expected*b/.125)
        self.assertIsNone(model.fc.weight.grad)
        with self.assertRaises(ValueError):
            nf.response(model,torch.zeros(7))

    def sample(self):
        torch.manual_seed(301)
        torch.set_num_threads(2)
        x=torch.rand(16,10,16,16,16)
        d=fit.Partition.__new__(fit.Partition)
        d.arm,d.valid,d.x='E',None,x
        d.y=torch.tensor([0.,1.,1.,1.]*4)
        d.ratios=x[:,2:].mean((2,3,4))/x[:,1:2].mean((2,3,4))
        d.folds,k=base.split(np.repeat(range(4),4),(0,3))
        return d,k,[x*.94,x*.78]

    def test_zero_slope_exactly_replays_single_and_paired_models(self):
        d,k,v=self.sample()
        for arm in nf.ARMS:
            variants = v if arm=='G' else None
            new,r=nf.run(d,arm,variants,101,k,np.zeros(8),epochs=2)
            if arm=='G':
                control,a=base.run_paired(d,v,101,k,'cpu',epochs=2)
            else:
                control,a=fit.run_fit(d,101,k,'cpu',epochs=2)
            self.assertEqual(a['excluded_logits'],r['excluded_logits'])
            for key,t in new.state_dict().items():
                self.assertTrue(torch.equal(t,control.state_dict()[key]))
            self.assertTrue(all(e['penalty']==0 for e in r['history']))

    def test_penalty_changes_fit_without_omitted_data(self):
        d,k,v=self.sample()
        slope=np.array([.006,-.006,.003,-.001,.001,-.002,.002,-.001])
        new,r=nf.run(d,'G',v,101,k,slope,epochs=2)
        self.assertGreater(sum(a['penalty'] for a in r['history']),0.)
        z=r['excluded_ids']
        d.ratios[z]+=10
        d.y[z]=1.-d.y[z]
        d.x[z]*=6.
        for x in v:x[z]*=5.
        other,b=nf.run(d,'G',v,101,k,slope,epochs=2)
        self.assertNotEqual(b['excluded_logits'],r['excluded_logits'])
        for key,t in new.state_dict().items():
            self.assertTrue(torch.equal(t,other.state_dict()[key]))
        control,_=base.run_paired(d,v,101,k,'cpu',epochs=2)
        self.assertFalse(torch.equal(control.regional.weight,new.regional.weight))


class AgeComparison(unittest.TestCase):
    def sample(self):
        age=np.repeat(np.arange(45,75),2)
        p=(age-age.min())/(age.max()-age.min())
        g=np.tile([.05,.95],30)
        rows=[dict(index=i,age=int(a),accepted=True,scores=dict(E=p[i],F=p[i],G=g[i],H=1-p[i]),
                   coverage=dict(acquired=5,brain=3,covered=3)) for i,a in enumerate(age)]
        return rows,{k:.5 for k in ns.ARMS}

    def test_paired_bootstrap_and_ties(self):
        rows,t=self.sample()
        rows[1].update(accepted=False,failure='unusable')
        data=ns.technical(rows,t,reps=256)
        keep=[r for r in rows if r['accepted']]
        self.assertTrue(data['estimable'])
        self.assertEqual(data['accepted'],59)
        self.assertLess(data['differences']['G_F']['absolute_age']['ci'][1],0)
        for arm in ns.ARMS:
            expected=spearmanr([r['age'] for r in keep],[r['scores'][arm] for r in keep]).statistic
            self.assertAlmostEqual(expected,data['models'][arm]['spearman']['estimate'])
        self.assertAlmostEqual(data['models']['F']['slope_decade']['estimate'],10/29)
        self.assertAlmostEqual(data['differences']['H_E']['absolute_age']['estimate'],0)
        self.assertEqual(data,ns.technical(rows,t,reps=256))

    def test_unchanged_metric_and_gate_failures(self):
        rows,t=self.sample()
        y=np.array([0,1]*15)
        a=np.tile([.1,.8],15)
        cuts={k:[.5]*30 for k in ns.ARMS}
        records=[{level:dict.fromkeys(ns.ARMS,v) for level in paired_report.LEVELS} for v in a]
        clinical=ns.clinical(y,records,cuts,reps=100)
        self.assertTrue(ns.advance(clinical,ns.technical(rows,t,reps=100))['recommend_fresh_test'])
        self.assertFalse(ns.advance(clinical,ns.technical(rows[:20],t,reps=100))['recommend_fresh_test'])
        repeated=deepcopy(rows)
        for r in repeated:r['scores']['G']=.7
        collapsed=ns.technical(repeated,t,reps=100)
        self.assertFalse(collapsed['estimable'])
        self.assertIsNone(collapsed['models']['G']['spearman']['estimate'])
        self.assertFalse(ns.advance(clinical,collapsed)['recommend_fresh_test'])
        x=deepcopy(clinical)
        x['arms']['G']['views']['clean']['auroc']=.95
        self.assertFalse(ns.advance(x,ns.technical(rows,t,reps=100))['recommend_fresh_test'])
        records[0][paired_report.LEVELS[-1]]={}
        new=ns.clinical(y,records,cuts,reps=100)
        self.assertEqual(new['differences']['G_F']['absolute']['missing'],1)
        self.assertLess(new['arms']['F']['average']['balanced']['mean'],1.)
        p2=paired_stats.stressed(y,{k:np.array([[s[k] if k in s else np.nan for s in row.values()]
                         for row in records]) for k in ('E','F')},cuts,paired_report.LEVELS,reps=100)
        self.assertEqual(new['arms']['F'],p2['arms']['F'])
