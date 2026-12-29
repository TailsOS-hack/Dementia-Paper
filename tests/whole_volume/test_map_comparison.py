"""Check packaged map comparisons against independent autograd on synthetic data."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase, mock
import json
import numpy as np
import torch
from cortex import scene, networks, inference, map_comparison as maps
from cortex.study import reference_fields as ref, reference_bounds as bounds


class MapComparison(TestCase):
    def example(self,offset):
        torch.manual_seed(10291)
        x=torch.randn(10,16,16,16)
        x[1]=(x[1]>.13).float()
        x[2:]=x[1]*torch.rand_like(x[2:])*.08
        x[5]=0
        models=[networks.make_model('E') for _ in range(3)]
        for m in models:
            with torch.no_grad():
                m.centre.copy_(torch.linspace(.035,.06,8))
                m.spread.copy_(torch.linspace(.013,.03,8))
                m.regional.weight.copy_(torch.linspace(-.43,.51,8))
        return x.numpy(),inference.Ensemble('E',models,dict(slope=.7,offset=offset,threshold=.5))

    def test_both_classes_match_direct_gradient_and_sign_check(self):
        for intercept in (-2.,2.):
            x,net=self.example(intercept)
            saved=x.copy()
            base=net.explain(x)
            self.assertEqual(base.called_ad,intercept>0)
            stats,fields=maps.compare(net,x,base)
            modes,_,called=ref.calculate(x,net,base.probability,base.signed)
            for k,f in fields.items():
                np.testing.assert_allclose(f,modes[k]['field'],atol=1e-13,rtol=0)
            mask=x[1]>.1
            d,factor,_=bounds.reconstruct(x,net,modes,called)
            sign=1. if called else -1.
            result,_=bounds.assess(sign*modes['original']['field'][mask],
                       sign*modes['foreground']['field'][mask],sign*d[:,mask],factor)
            self.assertEqual(stats['reversible'],result.get('top_both'))
            self.assertEqual(stats['wide'],result.get('top_wide'))
            comparison=ref.compare(modes,mask,called)
            for k in fields:
                self.assertEqual(stats[k],comparison[k+'_predicted_dice'])
            np.testing.assert_equal(saved,x)
            replay=net.explain(x)
            self.assertEqual(replay.probability,base.probability)
            np.testing.assert_equal(replay.signed,base.signed)

    def test_reject_wrong_target_layer_score_or_weights(self):
        x,net=self.example(2.)
        exp=net.explain(x)
        for change in [dict(called_ad=False),dict(threshold=.91),dict(signed=exp.signed+.01),
                       dict(layer=(2,2,2)),dict(probability=.47),dict(raw=[0.,0.,0.])]:
            with self.assertRaises(ValueError):
                maps.compare(net,x,replace(exp,**change))
        net.models[1].train()
        with self.assertRaises(ValueError):
            maps.compare(net,x,exp)

    def test_missing_decile_and_boundary(self):
        a=np.arange(-11,0,dtype='d')
        d=np.zeros((8,len(a)))
        stats=maps.metrics(a,a,a,d)
        self.assertTrue(all(v is None for v in stats.values()))
        a=np.arange(11,dtype='d')
        fg=np.ones_like(a)*maps.EPS
        d[1,-2:]=-3*maps.EPS
        d[3,-1]=.2
        fg[-1]=-.1
        stats=maps.metrics(a,fg,fg+d.sum(0),d)
        self.assertEqual(stats['reversible'],.5)
        self.assertEqual(stats['wide'],0.)
        self.assertIsNone(stats['foreground'])
        self.assertIsNone(maps.tenth(np.ones(100)))
        with self.assertRaises(ValueError):
            maps.metrics(a,fg,fg,d)

    def test_alternatives_exclude_background_and_keep_physical_order(self):
        x,net=self.example(-2.)
        base=net.explain(x)
        labels=np.ones_like(x[0],dtype='u1')
        labels[:2]=0
        case=SimpleNamespace(features=x)
        structures=SimpleNamespace(labels=labels,to_display=lambda a,c:a[::-1].copy())
        mask=scene.display_mask(x[1])
        result=maps.alternatives(net,case,structures,base,mask)
        _,fields=maps.compare(net,x,base)
        self.assertTrue(result['views'])
        for row,layer,raw in result['views']:
            expected=replace(base,signed=fields[row['key']]).target()[::-1].copy()
            expected[:2]=0.
            np.testing.assert_equal(raw,expected)
            self.assertFalse(layer[:2].any())
            self.assertEqual(row['peak'],list(np.unravel_index(expected.argmax(),labels.shape)))

    def test_broken_comparison_does_not_suppress_valid_original(self):
        x,net=self.example(-2.)
        base=net.explain(x)
        labels=np.ones_like(x[0],dtype='u1')
        case=SimpleNamespace(features=x,projector=SimpleNamespace(grid=np.eye(4)))
        structures=SimpleNamespace(labels=labels,original_labels=labels,to_display=lambda a,c:a.copy())
        comparison={}
        with mock.patch.object(maps,'alternatives',side_effect=ValueError('inconsistent')), \
             mock.patch('cortex.sensitivity.source_profile',side_effect=ValueError('unavailable')):
            info,view,_=scene.scores(case,structures,net,comparison=comparison)
        self.assertEqual(info['p'],base.probability)
        self.assertTrue(view.any())
        self.assertEqual(comparison,dict(unavailable=True))

    def test_round_trip_both_new_and_legacy_scene(self):
        x=np.arange(24,dtype='u1').reshape(2,3,4)
        labels=np.where(x<12,2,3).astype('u1')
        fine=np.where(x<12,101,102).astype('u1')
        a=np.where(x<12,1,3).astype('u1')
        def make(views):
            return scene.package(dict(mode='template',heat=True,analysis=None),
                   x,x,labels,x,fine,{2:'one',3:'two'},{101:'deep',102:'lateral'},
                   comparison=dict(reversible=.5,wide=.25,views=views))
        views=[(dict(key='foreground'),a,a),(dict(key='tissue'),a[::-1],a[::-1])]
        old,original=scene.decode(make([]))
        meta,data=scene.decode(make(views))
        self.assertEqual(old['format'],2)
        self.assertEqual(meta['format'],3)
        self.assertIsNone(meta['analysis'])
        self.assertEqual(meta['comparison']['views'][0]['shares'],[.25,.75,.25,.75])
        self.assertEqual(meta['comparison']['views'][1]['shares'],[.75,.25,.75,.25])
        np.testing.assert_equal(data['foreground'],a)
        np.testing.assert_equal(data['tissue'],a[::-1])
        for k,v in original.items():
            np.testing.assert_equal(data[k],v)
        self.assertNotIn('probability',json.dumps(meta))
        with self.assertRaises(ValueError):
            make([views[0],views[0]])

    def test_audit_detects_changed_color_peak_and_region(self):
        from cortex.study.parity import verify_alternatives
        x,net=self.example(-2.)
        base=net.explain(x)
        labels=np.where(np.indices(x[0].shape)[1]<8,2,3).astype('u1')
        case=SimpleNamespace(features=x,projector=SimpleNamespace(grid=np.eye(4)))
        structures=SimpleNamespace(labels=labels,to_display=lambda a,c:a.copy())
        variants=maps.alternatives(net,case,structures,base,scene.display_mask(x[1]))
        info,arrays=scene.decode(scene.package(dict(mode='scan',heat=True,analysis=dict(p=base.probability)),
                    labels,labels,labels,labels,np.zeros_like(labels),{2:'a',3:'b'},{},comparison=variants))
        def run():
            return verify_alternatives(net,case,np.eye(4),info,arrays)
        self.assertEqual(len(run()['maps']),2)
        layer=arrays['foreground']
        arrays['foreground']=255-layer
        with self.assertRaisesRegex(ValueError,'projection'):
            run()
        arrays['foreground']=layer
        view=info['comparison']['views'][0]
        peak=view['peak']
        view['peak']=[-1,-1,-1]
        with self.assertRaisesRegex(ValueError,'Peak'):
            run()
        view['peak']=peak
        view['shares'][0]+=.01
        with self.assertRaisesRegex(ValueError,'shares'):
            run()
