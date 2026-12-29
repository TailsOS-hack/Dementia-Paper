"""Synthetic tests only. Leakage, directional control, 3D network and center statistics."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.special import expit
import torch

from cortex import inference,networks
from cortex.study import (center_train as train,center_networks as net,center_sampling as design,
                          center_statistics as report,center_lock as seal,center_report as clinical,
                          statistics,structure)
from cortex.study.cache import write_json
from cortex.study.overlap import read


def roster():
    data=[]
    for j,name in enumerate(design.GROUPS):
        for i in range(12):
            fraction=(np.arange(8)+1)*.001+.00005*i
            o=dict(center=name,y=i%2,age=58+i+4*j,index=i,field='',vendor='',
                   sex='F' if i<6 else 'M')
            data.append(dict(i=len(data),origin=o,accepted=i!=9,ratios=fraction.tolist()))
    return data


def logs(records):
    rng=np.random.default_rng(911)
    result=[]
    for r in records:
        bit=design.group_key(r['origin']['center'])
        predictions={}
        for m in design.SPLITS:
            if bit&m:
                continue
            z=r['origin']['y']*.65+float(rng.normal(0,.45))
            scores={k:([z-.1,z,z+.1] if k in net.ARMS else [z])
                    for k in seal.ALL_KINDS if r['accepted'] or k=='T_all'}
            predictions[str(m)]=scores
        result.append(predictions)
    return result


def cube():
    v=torch.zeros(1,10,64,64,64)
    generator=torch.Generator().manual_seed(801)
    v[:,1,6:57,6:57,6:57]=1.
    v[:,0]=v[:,1]*torch.rand((64,64,64),generator=generator)
    v[:,2:]=v[:,1:2]*torch.rand((8,64,64,64),generator=generator)*.08
    return v


class Centers(unittest.TestCase):
    def test_complete_schedule(self):
        self.assertEqual(len(set(train.keys())),84)
        self.assertEqual(len({train.name(*k) for k in train.keys()}),84)
        for mask in seal.CALIBRATE:
            for group,inner in design.inner(mask).items():
                self.assertNotIn(group,design.groups(inner))
                self.assertEqual(set(design.groups(inner))|{group},set(design.groups(mask)))
        for invalid in (0,-1,1.,True,8):
            with self.assertRaises(ValueError):
                design.groups(invalid)
        with self.assertRaises(ValueError):
            design.inner(2)

    def test_failure_identity_and_minimum_cell(self):
        rows=roster()
        self.assertEqual(len(design.partition(rows,7)),33)
        self.assertEqual(len(design.partition(rows,7,True)),36)
        rows[1]['accepted']=False
        with self.assertRaises(ValueError):
            design.partition(rows,1)
        rows=roster()
        rows[0]['origin']['index']=rows[1]['origin']['index']
        with self.assertRaises(ValueError):
            design.partition(rows,1)

    def test_omitted_groups_do_not_affect_parameters(self):
        data=roster()
        for mask in seal.CALIBRATE[:-1]:
            first=train.subset(data,mask,'V')
            changed=copy.deepcopy(data)
            for row in changed:
                if row['origin']['center'] not in design.groups(mask):
                    row['origin'].update(y=1-row['origin']['y'],age=105)
                    row['accepted']=not row['accepted']
            for a,b in zip(first,train.subset(changed,mask,'V'),strict=True):
                np.testing.assert_array_equal(a,b)

    def test_local_class_totals_and_density(self):
        g0,g1,_=design.GROUPS
        group=np.array([g0]*4+[g1]*9)
        age=np.array([58,60,61,110]+[70]*9)
        y=np.array([0,0,1,1]+[0]*3+[1]*6)
        for adjust in (False,True):
            w=design.weight(y,group,age,adjust)
            self.assertAlmostEqual(w.mean(),1)
            self.assertAlmostEqual(w[group==g0].sum()/w[group==g1].sum(),2/3)
            for name in [g0,g1]:
                self.assertAlmostEqual(w[(group==name)&(y==0)].sum(),w[(group==name)&(y==1)].sum())
            self.assertLessEqual(design.effective(w),len(w))
            self.assertEqual(bool(w[2]>w[3]),adjust)
        with self.assertRaises(ValueError):
            design.weight(y[:2],group[:2],age[:2],True)

    def test_all_scaling_is_training_local(self):
        rows=roster()
        ids=design.partition(rows,3)
        original=train.setup('V',rows,ids,101)
        for row in rows:
            if row['i'] not in ids:
                row['ratios']=[.5]*8
        test=train.setup('V',rows,ids,101)
        self.assertTrue(torch.equal(test.spread,original.spread))
        self.assertTrue(torch.equal(test.centre,original.centre))
        self.assertTrue(torch.all(test.spread>=.0001))

    def test_directional_and_constant_control(self):
        rng=np.random.default_rng(57)
        x=rng.normal(size=(60,5))
        x[:,4]=2
        y=(x[:,0]<0).astype(int)
        for k in ('J','R'):
            frozen=design.fit(x,y,np.ones(len(x)),k)
            if k=='J':
                self.assertGreaterEqual(min(frozen['coef'][:-1]),0.)
                self.assertAlmostEqual(frozen['coef'][0],0.)
            else:
                self.assertLess(frozen['coef'][0],0.)
            self.assertTrue(np.isfinite(design.logits(x,frozen)).all())
            self.assertLess(frozen['gradient'],1.e-4)

    def test_measurements_match_torch(self):
        f=np.stack([np.linspace(.001,.008,8),np.zeros(8)])
        np.testing.assert_allclose(design.shape_terms(f),structure.measurements(torch.from_numpy(f)).numpy())
        self.assertEqual(design.shape_terms(f)[1,-1],0)


class CenterModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads=torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_mean_pool_output_and_gradient(self):
        v=torch.randn(2,3,8,6,4,requires_grad=True)
        a=net.mean2(v)
        b=torch.nn.functional.avg_pool3d(v,2)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a.sum(),v)[0],torch.autograd.grad(b.sum(),v)[0])
        with self.assertRaises(ValueError):
            net.mean2(v[:,:,:-1])

    def test_same_augmentation_before_choosing_axial_inputs(self):
        x=cube()
        for a,b in [('A','B'),('V','E')]:
            def transform(k):
                return net.augment(net.reduce_input(x,k),k,torch.Generator().manual_seed(11))
            q,r=transform(a),transform(b)
            self.assertTrue(torch.equal(q,r))
            if a=='V':
                torch.testing.assert_close(q[:,1:].sum((2,3,4)),
                                           x[:,1:].sum((2,3,4))/8,rtol=1.e-5,atol=1.e-5)
        self.assertTrue(train.empty_margin(x,4))
        x[0,1,-1,0,-1]=1
        self.assertFalse(train.empty_margin(x,4))

    def test_same_layout_as_original_and_cached_reduction(self):
        x=cube()
        for k in ['E','V']:
            m=net.model(k)
            m.fit_scaling(torch.tensor([[.02]*8,[.05]*8]))
            with torch.no_grad():
                m.regional.weight.fill_(.1)
            z,f=m(x,capture=True)
            y,_=m.reduced(net.reduce_input(x,k))
            torch.testing.assert_close(z,y,rtol=2.e-5,atol=2.e-6)
            self.assertEqual(f.shape,(1,28 if k=='E' else 48,16,16,16))
            if k=='E':
                old=networks.make_model(k)
                old.load_state_dict(m.state_dict())
                self.assertTrue(torch.equal(z,old(x)))
            with self.assertRaises(ValueError):
                m(net.reduce_input(x,k))

    def test_regional_weighting_alignment(self):
        f=torch.zeros(2,8,8,8,8)
        f[0,4,2,5,3]=.5
        f[1,0,4,4,4]=1.
        m=net.focus(f)
        self.assertEqual(tuple(m.shape),(2,1,8,8,8))
        self.assertEqual(float(m[0].mean()),1.)
        self.assertEqual(float(m[0,0,2,5,3]),512.)
        self.assertEqual(float(m[1].sum()),0.)

    def test_gradient_reaches_every_occupied_plane_and_map_is_score_matched(self):
        x=cube().requires_grad_(True)
        members=[]
        for s in net.SEEDS:
            torch.manual_seed(s)
            members.append(net.model('V'))
        wrapper=inference.Ensemble('E',members,dict(slope=1.1,offset=-.1,threshold=.55))
        p=networks.score([m(x) for m in members],1.1,-.1)
        grad=torch.autograd.grad(p,x)[0][0,0]
        used=x.detach()[0,1].sum((1,2))>0
        self.assertTrue((grad.abs().sum((1,2))[used]>0).all())
        item=wrapper.explain(x.detach())
        self.assertAlmostEqual(item.probability,p.item(),places=6)
        self.assertEqual(item.layer,(16,16,16))
        self.assertTrue(np.isfinite(item.signed).all())

    def test_auxiliary_loss_and_projection(self):
        x=cube()
        m=net.model('V')
        with torch.no_grad():
            m.regional.weight.fill_(-1)
        m.project()
        self.assertEqual(m.regional.weight.abs().sum().item(),0.)
        target=torch.ones(1)
        loss,logits=net.objective(m,net.reduce_input(x,'V'),target,torch.ones(1))
        self.assertAlmostEqual(float(loss.detach()),1.25*float(torch.nn.functional.binary_cross_entropy_with_logits(
            logits,target).detach()),places=6)
        loss.backward()
        self.assertGreater(m.encoder.body[1][0].weight.grad.abs().sum().item(),0.)

    def test_receipt_detects_tampering_and_wrong_groups(self):
        rows=roster()
        ids,_,w=train.subset(rows,3,'V')
        model=train.setup('V',rows,ids,101)
        r=dict(kind='V',mask=3,seed=101,device='cpu',indices=ids.tolist(),
               effective=design.effective(w),history=[[1,1.,2]])
        with tempfile.TemporaryDirectory() as temp:
            f=Path(temp)/'case'
            train.write_fit(f,model,r)
            proof=train.verify_fit(f,rows,3,'V',101,'cpu',1)
            loaded=train.load(f,'V',proof)
            self.assertTrue(torch.equal(model.centre,loaded.centre))
            with self.assertRaises(ValueError):
                train.verify_fit(f,rows,5,'V',101,'cpu',1)
            original=read(f.with_suffix('.json'))
            write_json(f.with_suffix('.json'),dict(original,indices=ids[:-1].tolist()))
            with self.assertRaises(ValueError):
                train.verify_fit(f,rows,3,'V',101,'cpu',1)
            with self.assertRaises(ValueError):
                train.load(f,'V',proof)
            write_json(f.with_suffix('.json'),original)
            f.with_suffix('.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                train.load(f,'V',proof)


class CenterCalibration(unittest.TestCase):
    def test_ineligible_missing_scores_count_as_errors(self):
        y=np.array([1]*10+[0]*10)
        p=np.linspace(.11,.93,20)[::-1]
        p[0]=np.nan
        self.assertEqual(seal.cutoff(y,p)[0],statistics.operating_point(y,p))
        p[1]=np.nan
        self.assertIsNone(seal.cutoff(y,p)[0])
        self.assertIsNotNone(seal.cutoff(y,p)[1])
        self.assertEqual(seal.cutoff(y,np.full(20,.4)),(None,None))

    def test_calibration_monotonic_and_ties(self):
        result=seal.calibrate([0,0,1,1],[[2],[1],[-1],[-3]])
        self.assertTrue(result['bounded'])
        self.assertEqual(result['slope'],.01)
        flat=seal.calibrate([0,0,1,1],[[1],[1],[1],None])
        self.assertIsNone(flat['slope'])
        self.assertIsNone(flat['threshold'])
        best=seal.cutoff([1,0,1,0],np.array([.9,.8,.7,.6]))
        self.assertEqual(best,(.7,.7))
        with self.assertRaises(ValueError):
            seal.cutoff([0,1],[.5,1.1])

    def test_forbidden_prediction_or_missing_component_detected(self):
        rows=roster()
        raw=logs(rows)
        seal.confirm_raw(rows,raw)
        key=str(7^design.group_key(rows[0]['origin']['center']))
        changed=copy.deepcopy(raw)
        changed[0]['7']=changed[0][key]
        with self.assertRaises(ValueError):
            seal.confirm_raw(rows,changed)
        changed=copy.deepcopy(raw)
        changed[0][key]['V']=changed[0][key]['V'][:2]
        with self.assertRaises(ValueError):
            seal.confirm_raw(rows,changed)
        changed=copy.deepcopy(raw)
        changed[9][key]['E']=[1,2,3]
        with self.assertRaises(ValueError):
            seal.confirm_raw(rows,changed)

    def test_withheld_labels_and_values_cannot_set_their_cutoff(self):
        rows=roster()
        raw=logs(rows)
        original=seal.compute(rows,raw)
        for group in design.GROUPS:
            subset=7^design.group_key(group)
            changed=copy.deepcopy(rows)
            scores=copy.deepcopy(raw)
            for i,row in enumerate(changed):
                if row['origin']['center']==group:
                    row['origin']['y']=1-row['origin']['y']
                    for v in scores[i].values():
                        for name,values in v.items():
                            v[name]=[100.*z-20 for z in values]
            new=seal.calibration(changed,scores,subset)
            self.assertEqual(new,original[str(subset)])
            self.assertTrue(all(rows[j]['origin']['center']!=group for j,_ in new['source']))

    def test_infeasible_target_does_not_delete_other_evidence(self):
        rows=roster()
        raw=logs(rows)
        cuts=seal.compute(rows,raw)
        cases=clinical.assemble(rows,raw,cuts)
        results=report.compare(cases,design.GROUPS,200)
        primary=results['overall']['models']['V']
        self.assertIsNone(primary['balanced_accuracy']['estimate'])
        self.assertIsNotNone(primary['balanced_rule_balanced_accuracy']['estimate'])
        self.assertIsNotNone(primary['auroc']['estimate'])
        self.assertEqual(primary['auroc']['valid'],200)
        self.assertFalse(report.priority(results,design.GROUPS)['priority'])
        self.assertEqual(primary['coverage']['estimate'],11/12)
        self.assertEqual(results['overall']['models']['T_all']['coverage']['estimate'],1.)
        wrong=copy.deepcopy(cuts)
        wrong['3']['models']['E']['threshold']=.25
        with self.assertRaises(ValueError):
            clinical.assemble(rows,raw,wrong)

    def test_weighted_pairs_match_repeated_people(self):
        y=np.array([0,1,0,1,0,1])
        z=np.array([.2,np.nan,.3,.3,.7,.9])
        age=np.array([58,75,74,72,76,80])
        w=report.counts(y,23,100)
        for band in (None,3.):
            actual,details=report.pair_ranks(y,z,age,w,band)
            for i,freq in enumerate(w):
                ids=np.repeat(np.arange(len(y)),freq)
                pos=ids[(y[ids]==1)&np.isfinite(z[ids])]
                neg=ids[(y[ids]==0)&np.isfinite(z[ids])]
                votes=[.5*(1+np.sign(z[a]-z[b])) for a in pos for b in neg
                       if band is None or abs(age[a]-age[b])<=band]
                if i==0:
                    self.assertEqual(details['pairs'],len(votes))
                if votes:
                    self.assertAlmostEqual(actual[i],float(np.mean(votes)))
                else:
                    self.assertTrue(np.isnan(actual[i]))

    def test_coverage_and_conditional_denominator(self):
        y=np.array([0,0,0,0,1,1,1,1])
        z=np.array([-1.,-1.,-1.,np.nan,1.,1.,np.nan,np.nan])
        record=dict(raw=z,p=expit(z),threshold=.5,balanced=.5)
        draws=report.counts(y,91,30)
        values,d=report.measures(y,record,draws,'threshold')
        self.assertEqual(d['accepted_balanced_accuracy'],1.)
        self.assertEqual(values['balanced_accuracy'][0],.625)
        self.assertEqual(values['sensitivity'][0],.5)
        self.assertEqual(values['specificity'][0],.75)
        self.assertEqual(d['ad_failures'],2)
        self.assertEqual(d['cn_failures'],1)

    def test_center_average_keeps_unavailable_values(self):
        a={'X':{'a':np.array([.9,.7,.8])}}
        b={'X':{'a':np.array([.3,np.nan,.7])}}
        merged=report.average({'A':a,'B':b},['A','B'])
        self.assertAlmostEqual(merged['X']['a'][0],.6)
        self.assertTrue(np.isnan(merged['X']['a'][1]))
        self.assertEqual(report.summary(merged['X']['a'])['valid'],1)

    def test_subgroup_complement_suppression(self):
        rows=roster()
        raw=logs(rows)
        table=clinical.assemble(rows,raw,seal.compute(rows,raw))
        for group,people in table.items():
            census=clinical.demographics(rows,people)
            self.assertTrue(census['sex']['suppressed'])
            self.assertTrue(census['vendor']['unavailable'])
            self.assertNotIn('groups',census['sex'])

    def test_selective_predictive_values(self):
        y=np.array([1,0,1,0,1,0])
        z=np.array([.2,.3,np.nan,-.3,-.5,np.nan])
        r=dict(raw=z,p=expit(z),threshold=.5,balanced=.5)
        draws=report.counts(y,13,20)
        _,detail=report.measures(y,r,draws,'threshold')
        self.assertEqual((detail['positive'],detail['negative']),(2,2))
        self.assertEqual((detail['ppv'],detail['npv']),(.5,.5))
        self.assertEqual(detail['failed'],2)
        _,detail=report.measures(y,dict(r,threshold=.99),draws,'threshold')
        self.assertIsNone(detail['ppv'])
        self.assertTrue(detail['collapsed'])

    def test_score_descriptions_available_without_decisions(self):
        y=np.array([0,1,1,0,1,0])
        z=np.array([-1.,0.,1.,np.nan,np.nan,0.])
        r=dict(raw=z,p=expit(z),threshold=None,balanced=None)
        draws=report.counts(y,27,30)
        results,data=report.assess(y,np.arange(len(y))+60,r,draws)
        self.assertTrue(np.isnan(results['balanced_accuracy']).all())
        self.assertEqual(data['scores']['average_precision'],(2/3+1)/2)
        self.assertAlmostEqual(data['scores']['bias'],0.)
        r['p']=np.full(6,np.nan)
        data=report.score_details(y,r)
        self.assertIsNone(data['mean'])
        self.assertEqual(data['raw_unique'],3)
        self.assertEqual(data['probability_unique'],0)
        self.assertIsNotNone(data['unscaled_brier'])

    def test_age_and_center_filters_preserve_source_rows(self):
        rows=roster()
        raw=logs(rows)
        data=clinical.assemble(rows,raw,seal.compute(rows,raw))
        part=clinical.age_limit(data)
        self.assertEqual(sum(len(v['ids']) for v in part.values()),34)
        self.assertEqual([i for i in part[design.GROUPS[0]]['ids']],list(range(2,12)))
        for g in design.GROUPS:
            self.assertTrue(np.all(part[g]['age']>=60))
            self.assertLessEqual(max(part[g]['age']),85)
        data[design.GROUPS[0]]['age'][:]=86
        self.assertIsNone(clinical.age_limit(data))

    def test_cpu_probability_at_machine_precision(self):
        params=dict(slope=.7522,offset=.4111)
        raw=[.118,-.33,.57]
        score=networks.score([torch.tensor([v]) for v in raw],**params)
        self.assertEqual(seal.probability(raw,params),score.item())
        self.assertEqual(seal.value(raw),torch.tensor(raw).mean().item())
        self.assertTrue(np.isnan(seal.probability(None,params)))
