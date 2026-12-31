"""Manufactured training exposures for the matched cortical analysis."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch
from torch.nn import functional as F

from cortex.study import cortical_models as model, cortical_train as fit, cortical_history as audit
from test_center_training import cube,roster


def records():
    rows = roster()
    for i,r in enumerate(rows):
        if r['accepted']:
            r.update(cortical=[.11+.01*(i%7),.21+.02*(i%3),.76+.01*(i%10)])
    return rows


def tiny(rows):
    obj = object.__new__(fit.base.Data)
    obj.records = rows
    obj.valid = np.array([r['accepted'] for r in rows])
    obj.cube = F.avg_pool3d(cube(),2).expand(len(rows),-1,-1,-1,-1).clone()
    return obj


class Training(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_quarantine_and_identical_support(self):
        failed = dict(i=0,accepted=False,origin={},failure='source_conflict')
        self.assertEqual(fit.combine(failed,dict(i=0,data=None,reason='upstream')),failed)
        for invalid in ('region',None):
            with self.assertRaises(ValueError):
                fit.combine(failed,dict(i=0,reason=invalid))
        ok = dict(i=1,accepted=True,origin={},tensor='original')
        e = dict(i=1,source='original',reason=None,data={'native':{'shares':[.15,.21,.9]}})
        self.assertEqual(fit.combine(ok,e)['cortical'],[.15,.21,.9])
        self.assertNotIn('tensor',fit.combine(ok,dict(e,data=None,reason='assignment')))
        for bad in [[.5,.6,.9],[.1,.2,.4],[0.,.1,.99]]:
            with self.assertRaises(ValueError):
                fit.combine(ok,dict(e,data={'native':{'shares':bad}}))

    def test_paired_design_and_control_optima(self):
        rows = records()
        self.assertEqual(len(set(fit.keys())),42)
        ctl = model.fit_controls(rows)
        for mask in fit.design.SPLITS:
            ids, y, w = audit.assignment(rows,mask)
            a,b,c = fit.base.subset(rows,mask,'V')
            self.assertEqual(ids,a.tolist())
            self.assertEqual(y,b.tolist())
            np.testing.assert_allclose(w,c,atol=1.e-14)
            doc = ctl[str(mask)]
            self.assertLess(audit.control(rows,mask,doc),1.e-4)
            self.assertEqual(doc['models']['Blank']['coef'][-2],0.)
            bad = deepcopy(doc)
            bad['models']['JTemporal']['mean'][-1] += .04
            with self.assertRaises(ValueError):
                audit.control(rows,mask,bad)

    def test_initialization_and_local_moments(self):
        rows = records()
        ids = fit.design.partition(rows,3)
        a,b = [model.initialize(k,rows,ids,101) for k in model.ARMS]
        previous = fit.base.setup('V',rows,ids,101)
        for k,v in previous.named_parameters():
            if not k.startswith('regional'):
                self.assertTrue(torch.equal(v,a.state_dict()[k]) and torch.equal(v,b.state_dict()[k]))
        torch.testing.assert_close(a.centre[:5],previous.centre)
        self.assertEqual(a.centre[-1],0.)
        self.assertLess(b.centre[-1],0.)
        for i,r in enumerate(rows):
            if i not in ids:
                r.update(cortical=[.8,.1,.7],ratios=[.101]*8)
        c = model.initialize('Temporal',rows,ids,101)
        for k,v in c.state_dict().items():
            self.assertTrue(torch.equal(v,b.state_dict()[k]))

    def test_explicit_field_and_translation(self):
        rows = records()
        ids = fit.design.partition(rows,7)
        x = cube()
        field = x[:,2:3]*5
        share = field.mean((2,3,4))
        for k in model.ARMS:
            m = model.initialize(k,rows,ids,307).eval()
            with torch.no_grad():
                m.regional.weight[:,:5] = .16
                m.regional.weight[:,5] = .23 if k=='Temporal' else 0.
                model.valid(m)
                for flip in [False,True]:
                    full = torch.cat([x,field],1)
                    if flip:
                        full = torch.roll(full.flip(-1),(-2,0,2),(-3,-2,-1))
                    value,acts = m(full[:,:10],full[:,10:],capture=True)
                    self.assertEqual(acts.shape,(1,49,16,16,16))
                    pooled = F.avg_pool3d(full[:,:10],2)
                    fast = m.reduced((pooled,share))[0]
                    torch.testing.assert_close(value,fast,atol=3.e-6,rtol=1.e-6)
                    neutral = m.read(acts,True)[0]
                    self.assertEqual(torch.equal(value,neutral),k=='Matched')
                with self.assertRaises(ValueError):
                    m(x,field[:,0])

    def test_paired_optimizer_and_reload(self):
        rows = records()
        data = tiny(rows)
        sample = audit.assignment(rows,1)
        trained = [fit.one(data,1,k,101,'cpu',epochs=2) for k in model.ARMS]
        docs = [v[1] for v in trained]
        audit.paired(*docs)
        for net,doc in trained:
            self.assertLess(audit.trajectory(doc,sample,2),2.e-6)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'trial'
                fit.base.write_fit(path,net,doc)
                receipt = dict(weights=fit.digest(path.with_suffix('.pt')),
                               record=fit.digest(path.with_suffix('.json')))
                copy = fit.load(path,doc['kind'],receipt)
                self.assertTrue(audit.equal(net.state_dict(),copy.state_dict(),doc,dict(doc,seconds=99)))
                with self.assertRaises(ValueError):
                    fit.load(path,doc['kind'],dict(receipt,weights='123'))
        failed = deepcopy(docs[1])
        failed['trace'][0]['logits'][0][1] += 1.
        with self.assertRaises(ValueError):
            audit.paired(docs[0],failed)
        with self.assertRaises(ValueError):
            audit.trajectory(failed,sample,2)
        changed = deepcopy(docs[0])
        changed['weights'][1] = 0.
        with self.assertRaises(ValueError):
            audit.trajectory(changed,sample,2)
