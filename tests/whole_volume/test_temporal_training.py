"""Training tests on invented tissue fractions. No images or trained study models."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

import numpy as np
import torch

from cortex.study import (temporal_train as train, temporal_network as net,
                          temporal_cells as cells, temporal_check as check)


def dummy():
    gen = np.random.default_rng(234)
    rows, tensors = [], []
    for i in range(13):
        ok = i<11 or i==12
        rows.append(dict(i=i,accepted=ok,origin=dict(index=i,center='Besga' if i<12 else 'COB',
                                                      y=i%2,age=66+i)))
        a = gen.integers(0,2,size=cells.SHAPE,dtype='u1')
        tensors.append(a if ok else None)
    return train.Inputs(rows,tensors)


class TemporalTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(2)
        cls.sample=dummy()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_exterior_always_zero(self):
        check.verify_offsets(net.OFFSETS)
        a=self.sample.x['Fine'][:1]
        for s in net.OFFSETS+((1,1,-1),(-1,-1,1),(0,0,0)):
            with self.subTest(s=s):
                y=net.jitter(a,[s]).numpy()
                p=np.pad(a.numpy(),[(0,0)]*3+[(1,1)]*3)
                index=tuple(slice(1-d,1-d+n) for n,d in zip(cells.FINE,s,strict=True))
                np.testing.assert_array_equal(y,p[(...,*index)])
        for bad in [[1,1,2],[-1],['1',0,0],[0,True,0]]:
            with self.assertRaises(ValueError):
                net.jitter(a,[bad])

    def test_full_and_partial_batches(self):
        x=self.sample
        for idx in ([0,1,2],[9],[8,3,2,0,4,6,5,7]):
            b=x.batch('Fine',idx,[(0,0,0)]*len(idx))
            self.assertTrue(torch.equal(b,x.x['Fine'][idx]))
        for idx in ([-1],[11],[],[0,0],list(range(9))):
            with self.assertRaises(ValueError):
                x.batch('Fine',idx,[(0,0,0)]*len(idx))

    def test_design_moments(self):
        self.assertEqual(len(list(train.assignments())),42)
        self.assertEqual(len(set(train.key(*r) for r in train.assignments())),42)
        for j,order,eta,shift,keep in train.schedule(17,7,809,36):
            self.assertTrue(0<eta<=.002)
            self.assertEqual(sorted(order.tolist()),list(range(17)))
            self.assertEqual(shift.shape,(17,3))
            self.assertTrue((np.abs(shift)<=1).all())
            self.assertEqual(keep.shape,(17,24))
            self.assertEqual(keep.dtype,bool)
        self.assertEqual(j,35)
        traces={train.stream(19,g,s) for g in train.groups.SPLITS for s in train.SEEDS}
        self.assertEqual(len(traces),21)

    def test_gradient_and_conservation(self):
        m,_=train.initial(101)
        m.eval()
        x=self.sample.x['Fine'][:1].clone().requires_grad_(True)
        logit,field,err=net.signed(m,x)
        self.assertEqual(field.shape,(2,6,8,6))
        self.assertAlmostEqual(logit,field.sum()+m.readout.bias.item(),places=6)
        self.assertLess(err['field'],1.e-7)
        m(x).backward()
        self.assertTrue((x.grad.abs().sum((2,3,4,5))>0).all())
        flipped=m(x.flip(1)).item()
        self.assertAlmostEqual(logit,flipped,places=6)
        _,mirror,_=net.signed(m,x.flip(1))
        np.testing.assert_allclose(mirror,field[::-1],rtol=0,atol=1e-8)
        with self.assertRaises(ValueError):
            m(x[:,:1])
        with self.assertRaises(ValueError):
            m(x,keep=torch.ones((1,24),dtype=torch.bool))
        m.train()
        with self.assertRaises(ValueError):
            m(x)

    def test_fitting_is_paired_and_group_limited(self):
        data=self.sample
        a,rec=train.fit(data,1,'Fine',101,'cpu',2)
        b,match=train.fit(data,1,'Coarse',101,'cpu',2)
        c,repeated=train.fit(data,1,'Fine',101,'cpu',2)
        for label in ('indices','draws','init','effective','parameters','mask'):
            self.assertEqual(rec[label],match[label])
        self.assertEqual(rec['indices'],list(range(11)))
        self.assertEqual(rec['history'],repeated['history'])
        different=False
        for t,u,v in zip(a.parameters(),b.parameters(),c.parameters(),strict=True):
            self.assertTrue(torch.equal(t,v))
            different|=not torch.equal(t,u)
        self.assertTrue(different)
        with TemporaryDirectory() as temp:
            folder=Path(temp)
            name=train.key(1,'Fine',101)
            train.base.write_fit(folder/name,a,rec)
            proof=train.verify_fit(folder,data.rows,1,'Fine',101,'cpu',2)
            model=train.load(folder,name,proof)
            self.assertFalse(model.training)
            self.assertTrue(torch.equal(model(data.x['Fine'][:1]),a(data.x['Fine'][:1])))
            f=folder/(name+'.json')
            result=json.loads(f.read_bytes())
            for column,wrong in [('indices',list(range(12))),('draws','changed'),('init','x'),
                                 ('kind','Coarse'),('history',rec['history'][:1]),('model','wrong')]:
                with self.subTest(column=column):
                    f.write_text(json.dumps(dict(result,**{column:wrong})))
                    with self.assertRaises(ValueError):
                        train.verify_fit(folder,data.rows,1,'Fine',101,'cpu',2)
                    with self.assertRaises(ValueError):
                        train.load(folder,name,proof)
