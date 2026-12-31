"""Analytic map cross-checks, including coordinate drift and absent support."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
import torch

from cortex.study import cortical_fields as test, cortical_field_check as check
from test_center_training import cube
from test_cortical_training import records


def ensemble(kind):
    rows = records()
    ids = test.seal.design.partition(rows,3)
    group = [test.seal.models.initialize(kind,rows,ids,k).eval() for k in (101,307,809)]
    with torch.no_grad():
        for m in group:
            m.centre[:5] = torch.tensor([-.04,-.04,-.04,.04,.5])
            m.spread[:5] = torch.tensor([.01,.01,.01,.01,.02])
            m.regional.weight[:,:5] = torch.tensor([.05,.1,.15,.2,.25])
            if kind=='Temporal':
                m.regional.weight[0,-1] = .36
    return group


class Maps(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.x = cube()
        cls.f = cls.x[:,2:3]*5.
        cls.spec = dict(slope=.9,offset=-.25,threshold=None,balanced=.48)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_gradients_on_both_arms_and_changes(self):
        items = {}
        for name in ('Temporal','Matched'):
            group = ensemble(name)
            with torch.no_grad():
                raw = [m(self.x,self.f).item() for m in group]
            row,maps = test.observe(group,self.x,self.f,raw,self.spec)
            self.assertEqual(row['neutral']==row['original'],name=='Matched')
            self.assertIsNone(row['reversed']['calls']['threshold'])
            items[name] = row
            args = [ensemble(name),self.x,self.f,self.spec,row]
            err,gap = check.verify_one(*args,maps)
            self.assertLess(err,1.e-5)
            self.assertLess(gap,1.e-7)
            altered = maps.copy()
            altered[1] = altered[1,...,::-1]
            with self.assertRaises(ValueError):
                check.verify_one(*args,altered)
            altered = deepcopy(row)
            altered['original']['calls']['zero'] = not altered['original']['calls']['zero']
            with self.assertRaises(ValueError):
                check.verify_one(*args[:-1],altered,maps)
        entries = [None,dict(arms=items),None]
        summary = test.summarize(entries)
        check.check_summary(entries,summary)
        self.assertEqual(summary['supported'],1)
        summary['arms']['Temporal']['neutral']['decisions']['zero']['different'] += 1
        with self.assertRaises(ValueError):
            check.check_summary(entries,summary)

    def test_analytic_gradient_against_centered_differences(self):
        for kind in ('Matched','Temporal'):
            m = ensemble(kind)[0]
            x = np.r_[np.linspace(-.9,.5,40),.04,.1,.04,.04,.04,.04,.02,.02,.15]
            z, neutral, g = check.head(m,x)
            self.assertEqual(z==neutral,kind=='Matched')
            for i in range(len(x)):
                v = np.zeros_like(x)
                v[i] = 1.e-7
                slope = (check.head(m,x+v)[0]-check.head(m,x-v)[0])/(2.e-7)
                self.assertAlmostEqual(slope,g[i],places=6)

    def test_zero_or_negative_support_and_nonfinite(self):
        a = np.zeros((16,)*3,'f')
        mask = self.x[0,1].numpy()>0
        self.assertIsNone(test.cosine(a,a))
        self.assertIsNone(test.positive(a,mask))
        a.fill(-.25)
        self.assertIsNone(test.positive(a,mask))
        self.assertAlmostEqual(test.cosine(a,-a),-1.)
        a[1,2,3] = np.nan
        with self.assertRaises(ValueError):
            test.cosine(a,a)

    def test_distribution_missingness(self):
        values = [None,-.65,-.1,None,0.,.7,.8,.9]
        doc = test.distribution(values)
        check.distribution(values,doc)
        self.assertEqual(doc['defined'],6)
        check.distribution([None],test.distribution([None]))
        with self.assertRaises(ValueError):
            check.distribution(values,dict(doc,defined=8))
