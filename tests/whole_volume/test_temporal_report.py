"""Manufactured estimates and orientation landmarks for the L11 analysis."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from cortex.study import temporal_audit as audit

from cortex.study import (temporal_report as report, temporal_probe as probe,
                          temporal_lock as lock, temporal_network as net)


def experiment(n=16):
    rows,raw,baseline=[],[],[]
    rng=np.random.default_rng(170)
    for i,site in enumerate(report.CENTERS):
        for j in range(n):
            index=len(rows)
            y=j%2
            received=i!=1 or j not in {1,2}
            local=received and not (i==2 and j==4)
            row=dict(i=index,origin=dict(center=site,index=j,age=65+j//2,y=y),accepted=local)
            a,b={},{}
            for m in lock.groups.SPLITS:
                if m&lock.groups.group_key(site):
                    continue
                z=(2*y-1)*.4+rng.normal()/2
                a[str(m)]={k:(rng.normal(size=3)+z).tolist() for k in lock.cells.ARMS} if local else {}
                b[str(m)]={'V':(rng.normal(size=3)+z).tolist()} if received else {}
            rows.append(row)
            raw.append(a)
            baseline.append(b)
    vlock={}
    for mask in lock.base.CALIBRATE:
        pairs=lock.base.composition(rows,mask)
        labels=[rows[i]['origin']['y'] for i,_ in pairs]
        v=[baseline[i][str(m)].get('V') for i,m in pairs]
        vlock[str(mask)]=dict(source=pairs,models={'V':lock.base.calibrate(labels,v)})
    values,methods=lock.calibrated(rows,raw,baseline,dict(calibrations=vlock))
    trials=report.arrange(rows,values,methods)
    shifts=[]
    for i,r in enumerate(rows):
        if not r['accepted']:
            shifts.append(None)
        else:
            entry=values[i][report.excluded(r['origin']['center'])]
            arms={k:dict(largest=(i+1)/100,flip=bool(i%3),original=entry[v][0],
                         errors=dict(field=0.,logit=0.,combined=0.,gradient=0.))
                  for k,v in lock.JOINT.items()}
            shifts.append(dict(i=i,arms=arms))
    assert audit.assignments(rows,dict(scores=values,local=raw),baseline,methods)==20
    return trials, shifts,rows,values,methods


class ProbeTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_known_positions(self):
        x=np.arange(2*6*8*6).reshape(2,6,8,6)
        centers=[[58,50,36],[61,48,76]]
        y,grids=probe.orient(x,centers)
        np.testing.assert_array_equal(y[0],x[0])
        self.assertEqual(y[1,2,4,5],x[1,2,4,0])
        np.testing.assert_array_equal(grids[1]@[2,4,5,1],[56.5,51.5,95.5,1])
        np.testing.assert_array_equal(grids[0]@[0,0,0,1],[37.5,21.5,15.5,1])
        self.assertEqual(np.linalg.det(grids[1][:3,:3]).round(),512)
        with self.assertRaises(ValueError):
            probe.orient(x,[[0,0,0],[2,2,-1]])

    def test_two_sides_and_six_offsets(self):
        models={k:[lock.train.initial(s)[0].eval() for s in lock.train.SEEDS]
                for k in lock.cells.ARMS}
        array=np.random.default_rng(73).integers(0,2,size=lock.cells.SHAPE,dtype='u1')
        region=dict(i=44,sides=[dict(center=[22,33,17]),dict(center=[22,31,68])],reason=None)
        local={}
        with torch.no_grad():
            for k in models:
                x=torch.from_numpy(lock.cells.representation(array,k))[None]
                local[k]=[q(x).item() for q in models[k]]
        v=[-.05,.01,.02]
        result=lock.compose(v,local)
        with TemporaryDirectory() as d:
            path=Path(d)
            t=probe.probe(path,44,models,region,array,v,local,result)
            params={k:[m.state_dict() for m in seq] for k,seq in models.items()}
            doc=path/'044.json'
            token=lock.digest(doc)
            self.assertEqual(audit.verify_probe(path,44,params,array,region,result,local,token),t)
            wrong=deepcopy(region)
            wrong['sides'][1]['center'][2]+=1
            with self.assertRaises(ValueError):
                audit.verify_probe(path,44,params,array,wrong,result,local,token)
            with np.load(path/'044.npz',allow_pickle=False) as f:
                self.assertEqual(f['fields'].shape,(2,2,6,8,6))
                self.assertEqual(f['grid'].shape,(2,4,4))
                for j,k in enumerate(models):
                    row=t['arms'][k]
                    self.assertAlmostEqual(row['original'],f['fields'][j].sum()+
                                           row['bias']+row['whole'],places=5)
                    self.assertEqual(len(row['shifts']),6)
                    self.assertEqual(row['largest'],max(abs(q['combined']-row['original'])
                                                       for q in row['shifts']))
            with self.assertRaises(ValueError):
                probe.write_pair(path/'044.npz',np.ones(1),np.ones(1))
            result['FullFine'][0]+=.1
            with self.assertRaises(ValueError):
                probe.probe(path,44,models,region,array,v,local,result)

    def test_shifts_are_joint(self):
        x=torch.zeros((1,*lock.cells.SHAPE))
        x[:,:,0,2,3,6]=1.
        x[:,:,0,0,0,0]=.3
        for delta in net.OFFSETS:
            y=net.jitter(x,[delta])
            np.testing.assert_array_equal(y.numpy(),probe.shift_reference(x.numpy(),delta))
            self.assertTrue(torch.equal(y[0,0],y[0,1]))

    def test_frozen_report(self):
        trials,items,rows,scores,recipe=experiment()
        result=report.measure(trials,65)
        shift=report.stability(trials,items,65)
        payload=dict(results=result,placement=shift)
        n=audit.metrics(rows,scores,recipe,items,payload,65)
        self.assertGreater(n,1200)
        tampered=deepcopy(payload)
        tampered['results']['overall']['contrasts']['FullFine-FullCoarse']['joint']['ci'][0]+=.05
        with self.assertRaises(ValueError):
            audit.metrics(rows,scores,recipe,items,tampered,65)
        for k in report.CENTERS:
            m=result[k]['models']
            self.assertEqual(m['FullFine']['auroc'],m['FullFine']['joint'])
            self.assertEqual(m['Fine']['joint']['total'],65)
            self.assertAlmostEqual(shift[k]['contrasts']['Fine-Coarse']['worst']['estimate'],0.)
        self.assertFalse(report.interpret(payload,payload)['follow_up'])
        self.assertFalse(report.interpret(payload,payload)['first']['coverage'])
        before=deepcopy(result)
        for t in before.values():
            del t['models']['V']['joint']
            if 'detail' in t:
                del t['detail']['V']['joint_pairs']
        report.check_previous(result,before)
        before['overall']['models']['V']['auroc']['estimate']=.017324
        with self.assertRaises(ValueError):
            report.check_previous(result,before)
        items[0]['arms']['Fine']['original']+=.1
        with self.assertRaises(ValueError):
            report.stability(trials,items,40)
        recipe['6']['source'][0][0]=0
        with self.assertRaises(ValueError):
            report.arrange(rows,scores,recipe)

    def test_gate_is_conjunctive(self):
        trials,items,*_=experiment()
        a=dict(results=report.measure(trials,16),placement=report.stability(trials,items,16))
        for k in report.CENTERS:
            cases=a['results'][k]['detail']
            cases['FullFine']['raw_scored']=cases['V']['raw_scored']
            cases['FullFine']['zero']['collapsed']=False
        for k in ('FullFine-FullCoarse','FullFine-V','FullCoarse-V'):
            a['results']['overall']['contrasts'][k]['joint']=dict(estimate=.1,ci=[.05,.2],valid=16,total=16)
        self.assertTrue(report.interpret(a,a)['follow_up'])
        bundle=dict(first=a,second=a,criteria=report.interpret(a,a))
        audit.gates(bundle)
        for flag in ('follow_up','external_validation','replace_application'):
            wrong=deepcopy(bundle)
            wrong['criteria'][flag]=not wrong['criteria'][flag]
            with self.assertRaises(ValueError):
                audit.gates(wrong)
        for change in ('direction','interval','displacement','single','coverage','undefined'):
            with self.subTest(reason=change):
                b=deepcopy(a)
                g=b['results'][report.CENTERS[1]]['detail']['FullFine']
                rank=b['results']['overall']['contrasts']
                if change=='direction':
                    rank['FullCoarse-V']['joint']['estimate']=-.1
                if change=='interval':
                    rank['FullFine-V']['joint']['ci'][0]=0.
                if change=='displacement':
                    b['placement']['overall']['contrasts']['Fine-Coarse']['worst']['estimate']=.1
                if change=='single':
                    g['zero']['collapsed']=True
                if change=='coverage':
                    g['raw_scored']-=1
                if change=='undefined':
                    rank['FullFine-FullCoarse']['joint']['valid']=15
                self.assertFalse(report.interpret(a,b)['follow_up'])
