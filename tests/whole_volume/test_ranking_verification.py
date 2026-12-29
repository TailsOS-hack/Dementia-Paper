"""Numerical and independent enumeration tests. All profiles and scores are artificial."""
from copy import deepcopy
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy.special import expit
import torch

from cortex import networks
from cortex.study import (freeze,matching_bounds as bounds,matched_ranking as p4,
                          paired_ranking as p3,ranking_recheck as arithmetic,
                          ranking_verification as audit)


class RankingChecks(unittest.TestCase):
    def test_newton_precision_even_if_separable(self):
        rng=np.random.default_rng(224)
        for p in [1,2,6,8,64]:
            y=np.arange(30)%3==0
            x=rng.normal(size=(30,p))
            x[:,0]=y*2.-1.
            if p>3:
                x[:,-1]=0.
            z=arithmetic.newton(x,y.astype(int))
            u=np.column_stack((x,np.ones(len(y))))
            d=np.r_[np.full(p,max(2.,p/2.)),.01]
            grad=np.sum(u*(expit((u*z).sum(1))-y)[:,None],axis=0)+d*z
            self.assertLess(np.max(np.abs(grad)),1.e-10)
        with self.assertRaises(ValueError):
            arithmetic.newton(x,np.ones(len(y)))

    def test_compare_controls_and_exact_tie(self):
        rng=np.random.default_rng(817)
        y=np.array([0]*11+[1]*21)
        for p in (1,2,8,64):
            x=rng.normal(size=(32,p))
            for pos,neg in ((31,0),(18,5),(12,6)):
                vote,diff,scaled,notes=audit.compare_control(x,y,pos,neg)
                self.assertEqual(arithmetic.control(x,y,pos,neg),vote)
                self.assertLess(scaled.max(),.0001)
                self.assertTrue(all('matmul' in k for k in notes))
            x[15]=x[4]
            self.assertEqual(arithmetic.control(x,y,15,4),.5)
        with self.assertRaises(ValueError):
            arithmetic.control(x,y,1,23)

    def test_warning_must_be_verified(self):
        x=np.zeros((32,1))
        y=np.array([0]*11+[1]*21)
        z=audit.explicit(x,y,28,0)
        def mock_output():
            warnings.warn('invalid value encountered in matmul',RuntimeWarning)
            return z.copy()
        with patch.object(p3,'controls',side_effect=lambda *_:mock_output()):
            vote,_,_,counts=audit.compare_control(x,y,28,0)
            self.assertEqual(vote,.5)
            self.assertEqual(counts,{'invalid value encountered in matmul':1})
        with patch.object(p3,'controls',return_value=z+np.array([0.,1.e-10])):
            with self.assertRaisesRegex(ValueError,'rank changed'):
                audit.compare_control(x,y,28,0)
        with patch.object(p3,'controls',return_value=z+3.):
            with self.assertRaisesRegex(ValueError,'materially'):
                audit.compare_control(x,y,28,0)
        with patch.object(p3,'controls',side_effect=lambda *_:warnings.warn('other',RuntimeWarning)):
            with self.assertRaisesRegex(ValueError,'diagnostic'):
                audit.compare_control(x,y,28,0)

    def test_graphs(self):
        rng=np.random.default_rng(404)
        for dimensions in ((5,2),(3,7),(2,2),(9,6)):
            for _ in range(6):
                g=rng.integers(-4,6,dimensions)
                g[g<0]=-1
                g[0,0]=0
                v=rng.integers(-2,3,(*g.shape,3))*.5
                v[g<0]=np.nan
                a,b=arithmetic.enumerate_largest(g,v)
                self.assertEqual(a,bounds.bounds(g,v,False))
                self.assertEqual(b,bounds.bounds(g,v,True))
                self.assertEqual(arithmetic.crossed(g,v,234,57044),bounds.crossed(g,v,234))
        with self.assertRaises(ValueError):
            arithmetic.enumerate_largest(np.zeros((4,4),int),np.ones((4,4,1)),10)
        with self.assertRaises(ValueError):
            arithmetic.enumerate_largest(-np.ones((4,4),int),np.ones((4,4,1)))

    def test_omissions_draws_seeds_and_totals(self):
        rng=np.random.default_rng(42)
        values={k:rng.integers(-3,4,(21,11,3,2) if k in 'AB' else (21,11,2)).astype('d')
                for k in p3.ARMS+freeze.CONTROLS}
        document=p3.summarize(values)
        votes,seeds={},{}
        for k,v in values.items():
            if k in ('A','B'):
                votes[k],seeds[k]=audit.merge(v)
            else:
                votes[k]=arithmetic.orders(v[:,:,0],v[:,:,1])
        self.assertEqual(audit.complete(votes,seeds,document),9)
        document['models']['B']['ties']+=1
        with self.assertRaises(ValueError):
            audit.complete(votes,seeds,document)

    def test_matching_verification(self):
        rng=np.random.default_rng(571)
        g=rng.integers(-1,6,(7,6))
        np.fill_diagonal(g,0)
        votes={k:rng.integers(0,3,g.shape)*.5 for k in p3.ARMS+freeze.CONTROLS+
               ('E','regional_only','spatial_only')}
        for k,m in votes.items():
            m[g<0]=np.nan
            if k in ('age','age_code'):
                m[g==0]=.5
        expected=bounds.summarize(g,votes)
        for v in audit.matched(votes,g,expected).values():
            self.assertEqual(v['measures'],16)
        wrong=deepcopy(expected)
        wrong['groups']['5']['closest']['low'][3]+=1.e-6
        with self.assertRaises(ValueError):
            audit.matched(votes,g,wrong)

    def test_source_index_and_component_order(self):
        torch.manual_seed(810)
        volume=torch.rand(32,10,12,12,12)
        source=SimpleNamespace(x=volume,y=torch.tensor([0]*11+[1]*21))
        samples=[(31,1),(11,3)]
        matrix=np.array([[32*s+t for s,t in samples]])
        with TemporaryDirectory() as tmp:
            target=Path(tmp)
            proof={}
            with torch.no_grad():
                for i,j in itertools.product(range(2),networks.SEEDS):
                    name=f'{i:03}_E_{j}'
                    test=sorted(samples[i])
                    model=networks.make_model('E').eval()
                    model.regional.weight.copy_(torch.rand_like(model.regional.weight))
                    predicted=model(volume[test])
                    weights=target/(name+'.pt')
                    file=target/(name+'.json')
                    torch.save(model.state_dict(),weights)
                    sig=audit.digest(weights)
                    p4.write_json(file,dict(seed=j,excluded_ids=test,excluded_logits=predicted.tolist(),
                                        training_ids=[i for i in range(32) if i not in test],
                                        arm='E',model_hash=sig))
                    proof[name]=[audit.digest(file),sig]
            p4.write_json(target/'proof.json',proof)
            scores,keys,err=audit.read_models(target,('E','regional_only','spatial_only'),source,matrix)
            self.assertLess(err,.001)
            self.assertEqual(list(keys.values()),samples)
            np.testing.assert_allclose(scores['E'],scores['regional_only']+scores['spatial_only'],
                                       atol=1.e-5,rtol=0.)
            with self.assertRaises(ValueError):
                audit.read_models(target,('E','regional_only','spatial_only'),source,matrix+1)
