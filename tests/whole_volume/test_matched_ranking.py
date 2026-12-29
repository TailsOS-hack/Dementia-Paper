"""Selected-pair scoring and independent enumeration on small synthetic graphs."""
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from cortex import networks
from cortex.study import matched_ranking as p4, matching_bounds as m


def slow(g,v,closest):
    # Generate the Cartesian product explicitly instead of reusing the recurrence.
    paths = []
    for cols in product(range(-1,g.shape[1]),repeat=g.shape[0]):
        pairs = [(i,j) for i,j in enumerate(cols) if j!=-1]
        if not pairs or len({j for _,j in pairs})!=len(pairs) or any(g[p]<0 for p in pairs):
            continue
        key = (len(pairs),-sum(g[p] for p in pairs) if closest else 0)
        paths.append((key,np.mean([v[p] for p in pairs],axis=0)))
    best = max(k for k,_ in paths)
    return best,[z for k,z in paths if k==best]


class MatchingTests(unittest.TestCase):
    def test_pairing_respects_age_codes_and_split(self):
        def row(age,code,y):
            return dict(split='train',age=age,code=code,y=y)
        r = [row(65.,'2',0),row(60,'2',1),row(63,'1',0),row(71,'2',1),row(63,'1',1)]
        (a,b),g = m.metadata(r)
        np.testing.assert_equal(a,[1,3,4])
        np.testing.assert_equal(b,[0,2])
        np.testing.assert_equal(g,[[5,-1],[-1,-1],[-1,0]])
        for change in [dict(split='val'),dict(code='F'),dict(age=62.5),dict(age=float('nan')),
                       dict(y=2),dict(age=True),dict(age='72')]:
            with self.assertRaises(ValueError):
                m.metadata([{**r[0],**change},*r[1:]])

    def test_exhaustive_random_check(self):
        rng = np.random.default_rng(902)
        for _ in range(24):
            gap = rng.integers(-3,6,(4,3)).clip(-1)
            gap[0,0] = 0
            z = rng.integers(-2,3,(4,3,4))*.5
            z[gap<0] = np.nan
            for flag in [False,True]:
                best,expected = slow(gap,z,flag)
                r = m.bounds(gap,z,flag)
                self.assertEqual(r['size'],best[0])
                self.assertEqual(r['assignments'],len(expected))
                self.assertEqual(r['minimum_distance'],-best[1] if flag else None)
                for key,fn in [('low',np.min),('mean',np.mean),('high',np.max)]:
                    np.testing.assert_allclose(r[key],fn(expected,axis=0),atol=1e-15)

    def test_difference_has_to_use_same_match(self):
        z = np.eye(3)
        x = np.stack([z,z,z-z],axis=2)
        r = m.bounds(np.ones((3,3),int),x,True)
        self.assertEqual(r['assignments'],6)
        self.assertEqual(r['mean'],[1/3,1/3,0])
        self.assertEqual(r['low'],[0.,0.,0.])
        self.assertEqual(r['high'],[1.,1.,0.])

    def test_matching_can_drop_both_classes(self):
        g = np.array([[1,4,-1],[5,-1,-1],[0,-1,-1],[-1,-1,-1]])
        x = np.ones((4,3,1))
        r = m.bounds(g,x,True)
        self.assertEqual((r['assignments'],r['size'],r['minimum_distance']),(1,2,4))
        self.assertEqual(m.bounds(g,x,False)['assignments'],2)
        for invalid in [-np.ones_like(g),g.astype(float),g*6,np.ones((1,13),int)]:
            with self.assertRaises(ValueError):
                m.bounds(invalid,x,True)
        with self.assertRaises(ValueError):
            m.bounds(g,x*.2,True)

    def test_bootstrap_matches_explicit_paired_sample(self):
        g = np.array([[0,-1,-1],[5,-1,3],[-1,-1,-1]])
        z = np.array([[1,.5,0],[0,1,.5],[1,.5,0]])
        vals = np.stack([z,-z],axis=2)
        vals[g<0] = np.nan
        r = m.crossed(g,vals,draws=500)
        rng = np.random.default_rng(57044)
        a,b = [rng.integers(0,3,(500,3)) for _ in range(2)]
        ref = []
        for aa,bb in zip(a,b,strict=True):
            keep = [vals[i,j] for i in aa for j in bb if g[i,j]>=0]
            if keep:
                ref.append(np.mean(keep,axis=0))
        self.assertEqual(r['undefined'],500-len(ref))
        self.assertGreater(r['undefined'],0)
        np.testing.assert_equal(r['estimate'],[.5,-.5])
        np.testing.assert_allclose([r['low'],r['high']],np.quantile(ref,[.025,.975],axis=0))
        vals[1,2] = np.nan
        with self.assertRaises(ValueError):
            m.crossed(g,vals)

    def test_summary_requires_exact_ties_and_complete_rows(self):
        g = (1-np.eye(5,dtype=int))*3
        votes = {arm:np.full(g.shape,.5) for arm in p4.freeze.CONTROLS+(
            'A','B','E','regional_only','spatial_only')}
        rows = m.summarize(g,votes,draws=100)
        for summary in rows['groups'].values():
            for key in ('low','estimate','high'):
                vals = summary['all_pairs'][key]
                self.assertEqual(vals,[0. if '-' in k else .5 for k in rows['columns']])
        self.assertEqual(rows['groups']['0']['closest']['assignments'],1)
        self.assertEqual(rows['groups']['5']['all_largest']['assignments'],120)
        for arm,invalid in [('age',1.),('age_code',0.),('E',np.nan),('B',.3)]:
            with self.assertRaises(ValueError):
                m.summarize(g,{**votes,arm:np.full(g.shape,invalid)},draws=100)
        votes.pop('A')
        with self.assertRaises(ValueError):
            m.summarize(g,votes,draws=100)

    def test_replay_and_fold_scaling(self):
        torch.manual_seed(7)
        y = np.array([0]*11+[1]*21)
        pair = (30,3)
        split,tag = p4.p3.assign(y,pair)
        ids = np.flatnonzero(split!=tag)
        x = torch.rand(2,10,16,16,16)
        t = torch.rand(32,8)
        model = networks.make_model('E').eval()
        model.fit_scaling(t[ids])
        with torch.no_grad():
            model.regional.weight.copy_(torch.randn_like(model.regional.weight))
        actual = p4.components(model,x)
        np.testing.assert_allclose(actual['E'],actual['regional_only']+actual['spatial_only'],
                                   atol=1e-6)
        def batch(excluded,device):
            np.testing.assert_array_equal(excluded,sorted(pair))
            return x,None,None
        data = SimpleNamespace(ratios=t,batch=batch)
        seed = networks.SEEDS[0]
        with TemporaryDirectory() as tmp:
            base = p4.p3.stem(Path(tmp),0,'E',seed)
            weights = base.with_suffix('.pt')
            torch.save(model.state_dict(),weights)
            row = dict(fold=tag,seed=seed,arm='E',device='cpu',training_ids=ids.tolist(),
                       excluded_ids=sorted(pair),model_hash=p4.digest(weights),
                       excluded_logits=actual['E'].tolist(),train_logits=[0.]*30,
                       history=[dict(epoch=i+1,weighted_loss=1.,augmented_accuracy=.5)
                                for i in range(networks.EPOCHS)])
            p4.write_json(base.with_suffix('.json'),row)
            replay,_ = p4.replay(Path(tmp),0,pair,seed,data,y)
            for k in actual:
                np.testing.assert_equal(replay[k],actual[k][::-1])
            for edit in [dict(training_ids=ids[:-1].tolist()+[30]),dict(fold=tag+1),
                         dict(arm='D'),dict(model_hash='invalid'),dict(history=[])]:
                with self.assertRaises(ValueError):
                    p4.validate({**row,**edit},y,pair,seed,weights)
            data.ratios[ids[0]] += 10
            with self.assertRaises(ValueError):
                p4.replay(Path(tmp),0,pair,seed,data,y)
            with self.assertRaises(ValueError):
                p4.store_once(base.with_suffix('.json'),{})
