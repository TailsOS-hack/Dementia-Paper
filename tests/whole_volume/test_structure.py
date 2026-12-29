"""WHV-I1. Synthetic controls for pooled ratios, constraints, maps and folds."""
from __future__ import annotations
from copy import deepcopy
import unittest
import numpy as np
import torch

from cortex.inference import Ensemble
from cortex import networks
from cortex.study import fit,norm_fit as training,paired_fit as base,structure as st
from cortex.study import structure_report as sr,norm_stats,paired_report


class Measurements(unittest.TestCase):
    def test_features_and_monotonicity(self):
        fractions = torch.tensor([[.3,.2,.01,.008,.002,.003,.1,.002]],requires_grad=True)
        expected = torch.tensor([[-.008,-.003,-.30,.01,.2]])
        torch.testing.assert_close(st.measurements(fractions),expected)
        for k in st.KINDS:
            model = st.Constrained(k)
            with torch.no_grad():
                model.regional.weight.fill_(1.)
                model.regional.weight[0,2]=-1
            model.project()
            self.assertEqual(model.regional.weight[0,2].item(),0.)
            model.fit_scaling(torch.cat([fractions*.5,fractions*1.5]))
            z = model.standardized(fractions)
            value = model.regional(z)
            g = torch.autograd.grad(value[0,0],fractions)[0][0]
            self.assertTrue(torch.isfinite(g).all())
            self.assertLess(float(g[3]),0)
            self.assertGreater(float(g[4]),0)
            self.assertLess(float(g[5]),0)
            self.assertGreater(float(g[2]),0)
            self.assertEqual(float(g[6]),0)
            self.assertTrue(torch.all(model.standardized(torch.zeros(4,8)).abs()<=2))

    def test_explicit_score_and_null_intensity_map(self):
        torch.set_num_threads(2)
        torch.manual_seed(190)
        x = torch.rand(10,16,16,16)
        x[1]=1.
        x[2:]*=.08
        x[6,:,8:,:]=.19
        cal = dict(slope=1.,offset=.1,threshold=.5)
        for k in st.KINDS:
            members = []
            for _ in networks.SEEDS:
                m=st.Constrained(k)
                with torch.no_grad():
                    m.regional.weight.fill_(.25)
                members.append(m)
            net=Ensemble('E',members,cal)
            item=net.explain(x)
            tab=sr.decompose(x.numpy(),net,item,k)
            self.assertLess(tab['replay'],1e-6)
            if k=='J':
                self.assertEqual(sum(t.numel() for t in members[0].parameters()),6)
                self.assertEqual(tab['intensity_l1'],0)
                self.assertEqual(tab['spatial'],0)
                self.assertGreater(float(np.ptp(item.signed)),0.)
                x2=x.clone()
                x2[0]=1-x2[0]
                self.assertEqual(item.probability,net.explain(x2).probability)
            else:
                self.assertGreater(tab['intensity_l1'],0.)

    def test_both_models_never_use_excluded_labels_or_transforms(self):
        torch.set_num_threads(2)
        for k in st.KINDS:
            torch.manual_seed(11)
            d=fit.Partition.__new__(fit.Partition)
            x=torch.rand(16,10,16,16,16)
            d.arm,d.valid,d.x='E',None,x
            d.y=torch.tensor([0.,1.]*8)
            d.ratios=x[:,2:].mean((2,3,4))/x[:,1:2].mean((2,3,4))
            d.folds,fold=base.split(np.repeat(range(4),4),(0,2))
            variants=[x*.92,x*.81]
            with self.assertRaises(ValueError):
                training.run(d,k,variants,101,fold,np.zeros(8),epochs=1)
            first,record=training.run(d,k,variants,101,fold,None,epochs=2)
            self.assertTrue(torch.all(first.regional.weight>=0))
            held=record['excluded_ids']
            d.y[held]=1-d.y[held]
            d.x[held]=0.
            d.ratios[held]+=100
            variants[0][held]=12.
            variants[1][held]=1.
            second,_=training.run(d,k,variants,101,fold,None,epochs=2)
            self.assertEqual(record['arm'],k)
            for t,v in first.state_dict().items():
                self.assertTrue(torch.equal(v,second.state_dict()[t]))

    def test_priority_requires_improvement_and_retained_rank(self):
        y=np.tile([0,1],16)
        cuts={a:[.5]*len(y) for a in 'EFIJ'}
        rows=[{k:dict(E=.5,F=.5,I=.2+.6*l,J=.6-.2*l) for k in paired_report.LEVELS}
              for l in y]
        data=norm_stats.clinical(y,rows,cuts,120,sr.CONTRASTS)
        self.assertTrue(sr.priority(data)['recommend_fresh_test'])
        other=deepcopy(data)
        other['differences']['I_J']['clean_balanced']['ci'][0]=0
        self.assertFalse(sr.priority(other)['recommend_fresh_test'])
        other=deepcopy(data)
        other['arms']['I']['views']['clean']['auroc']=None
        self.assertFalse(sr.priority(other)['recommend_fresh_test'])


class Motion(unittest.TestCase):
    def test_transfer_pairing_flow_and_sign(self):
        from cortex.study import motion_transfer as study
        levels=('standard','headmotion2')
        cuts=dict.fromkeys(study.ARMS,.5)
        rows=[]
        for n in range(8):
            for j,k in enumerate(levels):
                if (n,j)==(7,1):
                    continue
                rec=dict(condition=k,participant='test'+str(n))
                if (n,j) not in ((5,1),(6,0)):
                    scores=dict.fromkeys(study.ARMS,.38+.08*j)
                    scores['E']=.38+.20*j
                    rec.update(scores=scores)
                rows.append(rec)
        tab=study.matched(rows[::-1],cuts,levels[1])
        self.assertEqual(tab['participants'],8)
        self.assertEqual(tab['paired'],5)
        self.assertEqual(tab['missing'],dict(missing_motion=1,missing_standard=1,no_acquisition=1))
        self.assertAlmostEqual(tab['differences']['F_E']['absolute']['mean'],-.12)
        self.assertEqual(tab['differences']['F_E']['flip']['ci'],[-1.,-1.])
        with self.assertRaises(ValueError):
            study.matched(rows+rows[:1],cuts,levels[1])
        with self.assertRaises(ValueError):
            study.matched(rows[1:],cuts,levels[1])

    def test_r2_replay_matches_all_input_channels(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from cortex.study import motion_transfer as study
        from cortex.study.prepare import digest
        with TemporaryDirectory() as temp:
            d=Path(temp)
            x=np.broadcast_to(np.arange(10,dtype='f')[:,None,None,None],(10,64,64,64))
            path=d/'000.npz'
            np.savez_compressed(path,signal=x[0],occ=x[1],tissues=x[2:])
            row=dict(i=0,explained=True,archive=digest(path))
            np.testing.assert_array_equal(study.archive(d,row),x)
            with self.assertRaises(ValueError):
                study.archive(d,dict(row,archive='wrong'))
