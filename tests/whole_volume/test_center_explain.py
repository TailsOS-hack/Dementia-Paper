"""Clinical accuracy never enters these artificial 3D attribution tests."""
import json
import unittest

import numpy as np
import torch

from cortex.study import center_explain as explain,center_networks as nets,center_lock as lock


def array():
    rng=np.random.default_rng(880)
    x=np.zeros((10,64,64,64),'f')
    x[1,9:55,9:55,9:55]=1.
    x[0]=x[1]*rng.random(x[1].shape)
    x[2]=x[1]*.45
    x[3]=x[1]*.20
    x[4,23:39,24:39,27:37]=.05
    x[5,20:37,19:27,17:26]=.16
    x[6,17:27,20:27,17:38]=.07
    x[7,19:23,23:31,17:23]=.055
    x[8,14:57,9:48,14:46]=.09*x[1,14:57,9:48,14:46]
    x[9,22:39,18:40,17:42]=.08
    return x


def make(kind,cut=.45,slope=.85):
    members=[]
    for seed in nets.SEEDS:
        torch.manual_seed(seed)
        model=nets.model(kind)
        if kind in explain.SPATIAL:
            with torch.no_grad():
                if kind=='E':
                    model.regional.weight.fill_(.15)
                    model.centre.fill_(.004)
                    model.spread.fill_(.05)
                else:
                    model.regional.weight.fill_(.18)
                    model.centre.copy_(torch.tensor([-.004,-.001,-.48,.006,.47]))
                    model.spread.copy_(torch.tensor([.002,.0014,.1,.003,.1]))
        members.append(model.eval())
    return explain.Predictor(members,kind,dict(threshold=cut,slope=slope,offset=-.2 if slope else None))


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_separate_formulas_and_full_tensor(self):
        x=array()
        for kind in explain.SPATIAL:
            p=make(kind)
            z=lock.predict(p.models,x,kind)
            data,map_=explain.inspect(p,x,z,5)
            self.assertEqual(data['full'],p.score(x))
            self.assertEqual(data['full']['call'],data['full']['p']>=.45)
            self.assertEqual(map_.shape,(64,64,64))
            self.assertLess(data['map']['error'],1.e-6)
            self.assertLess(data['pool_difference'],2.e-4)
            self.assertGreater(data['gradient']['signal'],0)
            self.assertGreater(data['gradient']['other'],0)
            for axis in data['gradient']['axes']:
                self.assertEqual(axis['planes'],46)
                self.assertEqual(axis['planes'],axis['any'])
            self.assertEqual('without_local' in data,kind=='V')
            a=data['terms']
            self.assertAlmostEqual(data['full']['raw'],sum(a.values()),places=5)
            self.assertAlmostEqual(data['limited']['raw'],a['regional']+a['intercept'],places=5)
            self.assertEqual(a['local']==0,kind=='E')
            if kind=='V':
                self.assertAlmostEqual(data['without_local']['raw'],data['full']['raw']-a['local'],places=5)
            json.dumps(data,allow_nan=False)

    def test_nonlinear_derivatives_by_direct_differentiation(self):
        for kind in explain.SPATIAL:
            model=make(kind).models[0].double()
            d=model.fc.in_features
            for h,v in [(.0035,.0019),(0.,0.),(.0035,0.)]:
                z=np.r_[np.linspace(-.2,.3,d),[.43,.3,.005,h,v,.001,.009,.001]]
                layer=torch.tensor(z).double().reshape(1,-1,1,1,1).requires_grad_(True)
                value,_=model.read(layer)
                g=torch.autograd.grad(value.sum(),layer)[0].numpy().ravel()
                manual=explain.coefficients(model,z)
                np.testing.assert_allclose(g,manual,atol=1.e-8,rtol=1.e-10)
            with self.assertRaises(ValueError):
                explain.coefficients(model,z[1:])

    def test_missing_decision_is_never_invented(self):
        x=array()
        p=make('V',cut=None)
        row,s=explain.inspect(p,x,None,1)
        self.assertIsNotNone(row['full']['p'])
        self.assertIsNotNone(s)
        for key in ('full','limited','without_local'):
            self.assertIsNone(row[key]['call'])
        q=make('E',cut=None,slope=None)
        row,s=explain.inspect(q,x,None,1)
        self.assertIsNone(row['full']['call'])
        self.assertIsNone(row['full']['p'])
        self.assertIsNone(s)
        self.assertIsNotNone(row['full']['raw'])
        with self.assertRaises(ValueError):
            make('V',cut=.5,slope=None)

    def test_no_reuse_of_different_outputs_or_models(self):
        x=array()
        p=make('E')
        z=lock.predict(p.models,x,'E')
        with self.assertRaises(ValueError):
            p.score(x,[z[0]+.1,*z[1:]])
        with self.assertRaises(ValueError):
            explain.ensemble(p.models,'V',p.params)
        with self.assertRaises(ValueError):
            explain.inspect(make('A'),x,None,1)
        with self.assertRaises(ValueError):
            explain.inspect(p,x,[2.,3.,4.],1)
        for kind in ('A','B'):
            q=make(kind)
            self.assertEqual(q.score(x)['p'],float(q.net.predict(x[:1])[0][0]))

    def test_matched_cross_checks_and_no_fake_positive(self):
        x=array()
        blank=np.zeros(x.shape[1:],'f')
        self.assertEqual(explain.match(x,blank,1),(None,None))
        profile=explain.focus_profile(x,blank)
        self.assertFalse(profile['mask']['positive'])
        self.assertIsNone(profile['positive'])
        self.assertIsNone(profile['decile'])
        signal=np.asarray(x[1]*(x[0]+.1),'f')
        a,details=explain.match(x,signal,81)
        b,more=explain.match(x,signal,81)
        self.assertEqual(details,more)
        self.assertEqual(len(a),6)
        for i,mask in enumerate(a):
            if i:
                self.assertFalse((mask&a[0]).any())
            self.assertTrue(np.array_equal(mask,b[i]))
            self.assertEqual(mask.sum(),details['count']*64)
        self.assertAlmostEqual(details['fraction'],.10,places=3)

    def test_change_direction_and_magnitude_are_distinct(self):
        r=explain.effects(.6,[.8,.5,.4,.4,.4,.4])
        self.assertAlmostEqual(r['relative'],-.4)
        self.assertAlmostEqual(r['absolute'],0.)
        with self.assertRaises(ValueError):
            explain.effects(.5,[1.,.5,.2])

    def test_full_both_model_case(self):
        x=array()
        experts={k:make(k) for k in explain.SPATIAL}
        logits={k:lock.predict(v.models,x,k) for k,v in experts.items()}
        result=explain.audit_case(experts,x,logits,8)
        self.assertIsNotNone(result['agreement']['rank'])
        self.assertIsNotNone(result['E']['edit'])
        for k in ('all','intensity'):
            self.assertGreater(result['E']['edit'][k]['dose'],0.)
            self.assertLessEqual(abs(result['E']['edit'][k]['high']),1.)
        json.dumps(result,allow_nan=False)
