"""Artificial scans for WHV-L13. No MRI files or participant metadata required."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from scipy.special import expit

from cortex.study import (center_sampling as groups, center_lock as previous,
                          center_train as base, neighborhood as n, neighborhood_train as training,
                          neighborhood_input as inputs, neighborhood_lock as lock)
from cortex.study.cache import write_json
from cortex.study.overlap import read


def volume(seed=305):
    rng=np.random.default_rng(seed)
    x=np.zeros((10,32,32,32),dtype='f')
    x[1]=rng.random((32,32,32),dtype='f')
    x[0]=rng.normal(size=(32,32,32))*x[1]
    x[2:]=rng.random(x[2:].shape,dtype='f')*x[1]/8.
    return x


def fractions(x):
    value=x[1:].sum((1,2,3),dtype='d')
    return (value[1:]/value[0]).tolist()


def records(count=3):
    rng=np.random.default_rng(305)
    rows=[]
    for c in groups.GROUPS[:count]:
        for i in range(11):
            idx=len(rows)
            origin=dict(center=c,index=i,age=51+i,y=i%2)
            item=dict(i=idx,origin=origin,accepted=i!=10)
            if item['accepted']:
                item.update(ratios=(rng.random(8)*.03).tolist())
            rows.append(item)
    return rows


def baselines(rows):
    fields=[{'J':groups.shape_terms([r['ratios']])[0].tolist()} if r['accepted'] else {}
            for r in rows]
    table={str(m):{'J':groups.fit_control(rows,fields,m,'J')} for m in groups.SPLITS}
    raw=[]
    for i,r in enumerate(rows):
        bit=groups.group_key(r['origin']['center'])
        value={}
        for mask in groups.SPLITS:
            if mask&bit:
                continue
            score=i*.5%3-.5
            entry={'T_all':[score]}
            if r['accepted']:
                for k in previous.ALL_KINDS:
                    entry[k]=[score]*(3 if k in previous.nets.ARMS else 1)
                model=table[str(mask)]['J']['model']
                entry['J']=groups.logits([fields[i]['J']],model).tolist()
            value[str(mask)]=entry
        raw.append(value)
    return table,raw


class CellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_every_plane_and_corner_contributes(self):
        source=np.zeros((10,64,64,64),dtype='f')
        axis=np.arange(64)
        source[0,axis,axis,axis]=axis+1
        source[1:3,axis,axis,axis]=1.
        out=n.integrate(source,fractions(source))
        self.assertEqual(out.shape,(10,32,32,32))
        idx=np.arange(32)
        np.testing.assert_array_equal(out[0,idx,idx,idx],(4*idx+3)/8.)
        np.testing.assert_array_equal(out[1,idx,idx,idx],.25)
        self.assertEqual(np.count_nonzero(out[1]),32)
        with self.assertRaises(ValueError):
            n.integrate(source,[.5]+[0.]*7)
        with self.assertRaises(ValueError):
            n.integrate(source[:,:,:63],[1.]+[0.]*7)
        source[2,1,0,1]=-1
        with self.assertRaises(ValueError):
            n.integrate(source,[1.]+[0.]*7)

    def test_independent_block_sum(self):
        src=np.repeat(np.repeat(np.repeat(volume(),2,1),2,2),2,3)
        src[:,::2]*=.35
        expected=sum(src[:,a::2,b::2,c::2].astype('d')/8 for a in range(2)
                     for b in range(2) for c in range(2))
        np.testing.assert_array_equal(n.integrate(src,fractions(src)),expected.astype('f'))

    def test_near_excludes_center_and_never_wraps(self):
        x=volume()
        x[0]=0.
        x[0,0,0,0]=13.
        y=n.features(x,'Near').reshape(32,32,32,30)
        self.assertTrue(np.all(y[0,0,0,[0,10,20]]==[13,0,0]))
        self.assertEqual(np.count_nonzero(y[...,10]),7)
        self.assertEqual(y[1,1,1,10],.5)
        self.assertEqual(y[1,1,1,20],6.5)
        self.assertEqual(y[-1,0,0,10],0.)
        x[0,7,6,5]=26.
        self.assertEqual(np.count_nonzero(n.features(x,'Near')[:,10]),33)

    def test_manual_moments(self):
        x=volume().astype('d')
        for k in ('Set','Near'):
            a=n.features(x.astype('f'),k)
            for place in ((0,1,0),(11,13,23),(31,31,31)):
                j=np.ravel_multi_index(place,(32,)*3)
                if k=='Near':
                    padded=np.pad(x,((0,0),(1,1),(1,1),(1,1)))
                    key=tuple(slice(i,i+3) for i in place)
                    cells=np.delete(padded[(slice(None),*key)].reshape(10,-1),13,axis=1)
                else:
                    cells=np.delete(x.reshape(10,-1),j,axis=1)
                reference=np.r_[x.reshape(10,-1)[:,j],cells.mean(1),(cells**2).mean(1)]
                np.testing.assert_allclose(a[j],reference,atol=1e-8,rtol=1e-7)

    def test_order_invariance_after_reduction(self):
        x=volume()
        order=np.random.default_rng(24).permutation(n.CELLS)
        b=x.reshape(10,-1)[:,order].reshape(x.shape)
        np.testing.assert_allclose(n.features(x,'Set')[order],n.features(b,'Set'),atol=1e-12)
        self.assertGreater(np.max(abs(n.features(x,'Near')[order]-n.features(b,'Near'))),.1)
        for k in n.ARMS:
            reflected=x.transpose(0,3,1,2)[:,:,:,::-1]
            ref=n.features(x,k).reshape(32,32,32,30).transpose(2,0,1,3)[:,:,::-1]
            np.testing.assert_allclose(n.features(reflected,k),ref.reshape(-1,30),atol=1e-10)

    def test_labels_remove_direct_intensity_only(self):
        x=volume()
        a=n.features(x,'Labels')
        self.assertGreater(a[:,12].sum(),0)
        self.assertEqual(np.count_nonzero(a[:,[0,10,20]]),0)
        x[0]=x[0]**2+10
        np.testing.assert_array_equal(a,n.features(x,'Labels'))
        np.testing.assert_array_equal(a,n.features(x,'Near')*n.factors([1.15],'Labels')[0].numpy())

    def test_direct_gain_and_quadratic_term(self):
        x=volume()
        for k in ('Near','Set'):
            for a in (.85,1.,1.15):
                y=x.copy()
                y[0]*=a
                pred=n.features(x,k)*n.factors([a],k)[0].numpy()
                np.testing.assert_allclose(n.features(y,k),pred,rtol=3.e-7,atol=2.e-8)
        for val in ([1.16],[.8],[np.nan],[]):
            with self.assertRaises(ValueError):
                n.factors(val,'Labels')
        with self.assertRaises(ValueError):
            n.features(x,'missing')

    def test_empty_tissue_and_denominators(self):
        x=volume()
        x[5]=0
        p,empty=n.pools(x)
        self.assertEqual(np.flatnonzero(empty).tolist(),[4])
        np.testing.assert_allclose(p.sum(1,dtype='d'),~np.array(empty),rtol=1.e-7)
        self.assertEqual(np.count_nonzero(p[4]),0)
        with self.assertRaises(ValueError):
            n.pools(x*0)
        x[2]=np.nan
        with self.assertRaises(ValueError):
            n.pools(x)

    def test_initial_model_and_weighted_objective(self):
        x=volume()
        m,token=training.initial(101)
        self.assertEqual(n.PARAMETERS,737)
        self.assertEqual(token,training.initial(101)[1])
        self.assertNotEqual(token,training.initial(307)[1])
        a=lock.array(x,'Near').expand(2,-1,-1)
        p=lock.weight(x).expand(2,-1,-1)
        y=torch.tensor([1.,0.],dtype=torch.float64)
        w=torch.tensor([.1,1.9],dtype=torch.float64)
        z=torch.tensor([-.5,.2],dtype=torch.float64)
        m.double()
        loss,out=n.objective(m,a,p,z,y,w)
        torch.testing.assert_close(out,z)
        with torch.no_grad():
            m.head.bias.fill_(1.)
        loss,out=n.objective(m,a,p,z,y,w)
        torch.testing.assert_close(out,z+1)
        value=(z+1).numpy()
        hand=(-np.log(expit(value*np.array([1.,-1.])))+.02)*w.numpy()
        self.assertAlmostEqual(float(hand.mean()),loss.item(),places=12)
        with self.assertRaises(ValueError):
            m(a[:,:-1],p)
        with self.assertRaises(ValueError):
            m(a,p[:,:8])

    def test_fold_pairing_and_draws(self):
        keys=list(training.assignments())
        self.assertEqual(len(keys),63)
        self.assertEqual(len(set(keys)),63)
        self.assertEqual(training.stream(15,3,809),training.stream(15,3,809))
        self.assertNotEqual(training.stream(15,3,809),training.stream(15,5,809))
        p=np.random.default_rng(809+1009*3)
        for i,order,rate,gain in training.schedule(15,3,809,36):
            np.testing.assert_array_equal(order,p.permutation(15))
            self.assertTrue(np.all((gain>=.85)&(gain<=1.15)))
            self.assertTrue(0<rate<=.003)
            if i==0:
                self.assertEqual(rate,.001)
        self.assertEqual(i,35)
        with self.assertRaises(ValueError):
            training.key(7,'E',307)

    def test_control_rebuild_rejects_offset_and_coefficient_changes(self):
        rows=records()
        table,raw=baselines(rows)
        models=inputs.controls(rows,table,raw)
        self.assertEqual(set(models),set(groups.SPLITS))
        saved=copy.deepcopy(table)
        saved['1']['J']['model']['coef'][0]+=1.e-3
        with self.assertRaises(ValueError):
            inputs.controls(rows,saved,raw)
        raw[0]['6']['J'][0]+=1.e-4
        with self.assertRaises(ValueError):
            inputs.controls(rows,table,raw)

    def test_no_held_out_source_in_offsets(self):
        rows=records()
        t,raw=baselines(rows)
        first=inputs.controls(rows,t,raw)
        rows[0]['origin']['age']=93
        rows[1]['ratios']=[.03]*8
        second=inputs.controls(rows,*baselines(rows))
        for key in (2,4,6):
            self.assertEqual(first[key],second[key])
        self.assertNotEqual(first[7],second[7])

    def test_double_precision_and_failures(self):
        offset={'J':[1.e-10],'E':[1.,2.,3.]}
        arms={arm:[1.e16,3.,-1.e16] for arm in n.ARMS}
        row=lock.compose(offset,arms)
        self.assertEqual(row['Near'],[1.+1.e-10])
        self.assertEqual(row['E'],offset['E'])
        self.assertEqual(lock.compose({'T_all':[0.]},{}),{})
        with self.assertRaises(ValueError):
            lock.compose(offset,{})
        with self.assertRaises(ValueError):
            lock.combine(1.,[.2,.3])
        with self.assertRaises(ValueError):
            lock.combine(1.,[.2,.3,np.nan])
        del arms['Labels']
        with self.assertRaises(ValueError):
            lock.compose(offset,arms)

    def test_calibration_recomputed_and_all_failures_retained(self):
        rows=records()
        _,raw=baselines(rows)
        parts=[{key:{k:[0.]*3 for k in n.ARMS} if r['accepted'] else {}
                for key in pred} for r,pred in zip(rows,raw,strict=True)]
        prior=dict(calibrations=previous.compute(rows,raw))
        scores,recipes=lock.calibrated(rows,parts,raw,prior)
        self.assertEqual(len(scores),33)
        self.assertEqual(sum(not bool(v) for r in scores for v in r.values()),9)
        for record in recipes.values():
            for k in n.ARMS:
                self.assertEqual(record['models'][k],record['models']['J'])
        parts[0]['1']=parts[0].pop('2')
        with self.assertRaises(ValueError):
            lock.calibrated(rows,parts,raw,prior)

    def test_training_round_trip_and_integrity(self):
        rows=records(1)
        grids=[volume(i) for i in range(10)]+[None]
        for i in range(10):
            rows[i]['ratios']=fractions(grids[i])
        frozen=dict(kind='J',mean=[0.]*5,spread=[.1]*5,coef=[1.]*5+[0.])
        bank=inputs.Bank(rows,grids,{m:frozen for m in groups.SPLITS},'cpu')
        with self.assertRaises(ValueError):
            bank.batch('Near',[10],[1.])
        with self.assertRaises(ValueError):
            bank.batch('Near',[1,1],[1.,1.])
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            logs=[]
            for k in n.ARMS:
                actual,p=bank.batch(k,[1],[1.])
                np.testing.assert_array_equal(actual[0].numpy(),n.features(grids[1],k))
                np.testing.assert_array_equal(p[0].numpy(),n.pools(grids[1])[0])
                net,log=training.fit(bank,1,k,101,'cpu',epochs=2)
                name=training.key(1,k,101)
                base.write_fit(out/name,net,log)
                proof=training.verify_fit(out,rows,1,k,101,'cpu',epochs=2)
                loaded=training.load(out,name,proof)
                self.assertGreater(net.head.weight.abs().sum().item(),0.)
                torch.testing.assert_close(net(actual,p),loaded(actual,p),rtol=0,atol=0)
                logs.append(log)
            for key in ('draws','init','indices','effective','parameters'):
                self.assertTrue(all(entry[key]==logs[0][key] for entry in logs))
            path=out/(name+'.json')
            value=read(path)
            value['draws']='altered'
            write_json(path,value)
            with self.assertRaises(ValueError):
                training.verify_fit(out,rows,1,k,101,'cpu',epochs=2)
            with self.assertRaises(ValueError):
                training.load(out,name,proof)
