"""Independent synthetic checks of L13 map values, position, calibration and decision rules."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from cortex.study import (neighborhood as n, neighborhood_lock as lock,
                          neighborhood_probe as probe, neighborhood_audit as audit,
                          neighborhood_report as report)
from cortex.study.prepare import digest


def experiment(nrecords=16):
    rng=np.random.default_rng(307)
    rows,parts,baseline=[],[],[]
    for index,site in enumerate(report.CENTERS):
        for j in range(nrecords):
            i=len(rows)
            y=j%2
            ok=index!=1 or j not in {1,2,3}
            rows.append(dict(i=i,origin=dict(center=site,index=j,age=65+j//2,y=y),accepted=ok))
            a,b={},{}
            for m in lock.groups.SPLITS:
                if m&lock.groups.group_key(site):
                    continue
                z=(2*y-1)*.4+rng.normal()/2
                a[str(m)]={k:rng.normal(size=3).tolist() for k in n.ARMS} if ok else {}
                b[str(m)]={'J':[z],'E':(rng.normal(size=3)+z).tolist()} if ok else {'T_all':[0.]}
            parts.append(a)
            baseline.append(b)
    methods={}
    for mask in lock.base.CALIBRATE:
        pairs=lock.base.composition(rows,mask)
        labels=[rows[i]['origin']['y'] for i,_ in pairs]
        references={k:lock.base.calibrate(labels,[baseline[i][str(m)].get(k) for i,m in pairs])
                    for k in ('J','E')}
        methods[str(mask)]=dict(source=pairs,models=references)
    values,cuts=lock.calibrated(rows,parts,baseline,dict(calibrations=methods))
    trials=report.arrange(rows,values,cuts)
    checks=[]
    for i,r in enumerate(rows):
        if not r['accepted']:
            checks.append(None)
            continue
        entry=values[i][report.excluded(r['origin']['center'])]
        arms={}
        for k in n.ARMS:
            variants=(*probe.VARIANTS,'all') if k=='Set' else probe.VARIANTS
            edits={}
            for t in variants:
                gap=.3*(i%3-1) if t=='support' and k!='Set' else 0.
                z=entry[k][0]
                edits[t]=dict(change=gap,absolute=abs(gap),worst=abs(gap),flip=(z>=0)!=(z+gap>=0))
            arms[k]=dict(changes=edits,original=entry[k][0],baseline=entry['J'][0],net=.02*i,
                         errors=dict(gradient=0.,field=0.,reconstruction=0.,combined=0.))
        checks.append(dict(i=i,arms=arms))
    assert audit.assignments(rows,dict(scores=values,corrections=parts),baseline,cuts)==20
    return trials,checks,rows,values,cuts


def image():
    rng=np.random.default_rng(809)
    a=rng.uniform(size=(10,32,32,32)).astype('f')
    a[1,:4]=0
    a[2:]*=a[1]/10
    a[6]=0
    a[0]=(a[0]-.5)*a[1]
    return a


def ensemble():
    torch.manual_seed(77)
    bank=[]
    for j in range(3):
        model=n.Correction().double().eval()
        with torch.no_grad():
            model.head.weight.uniform_(-.6,.6)
            model.head.bias.fill_(.2*j-.1)
        bank.append(model)
    return bank


class NeighborhoodChecks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_oblique_placement_and_edges(self):
        c=2**-.5
        source=np.array([[3.2*c,-3.2*c,0.,-12.],[3.2*c,3.2*c,0.,17.],
                         [0.,0.,-4.,40.],[0.,0.,0.,1.]])
        out=probe.frame(source)
        audit.verify_frame(out,source)
        np.testing.assert_allclose(out[:3,3],[-12.,17.+3.2*c,38.])
        out[2,3]+=2
        with self.assertRaises(ValueError):
            audit.verify_frame(out,source)
        with self.assertRaises(ValueError):
            probe.frame(np.zeros((4,4)))

    def test_float32_rounding_at_a_midpoint(self):
        # Both orders use double precision. Adding two half-ULPs separately
        # can change which side of a float32 midpoint survives the final cast.
        q=np.zeros((10,64,64,64),dtype='f')
        q[1]=1.
        small=2.**-53
        first=[1.,0.,small,small,2.**-24,0.,0.,0.]
        second=[1.,0.,2.**-24,0.,small,0.,small,0.]
        q[0,:2,:2,:2]=np.reshape(first,(2,2,2))
        q[0,:2,:2,2:4]=np.reshape(second,(2,2,2))
        reduced=n.integrate(q,np.zeros(8))
        observed,check=audit.integration(q,reduced)
        start=np.float32(.125)
        self.assertEqual(observed[0,0,0,0],np.nextafter(start,np.float32(1.)))
        self.assertEqual(observed[0,0,0,1],start)
        self.assertEqual(check['serial_different'],1)
        self.assertEqual(check['adjacent'],1)
        self.assertEqual(check['maximum'],np.spacing(start))
        self.assertEqual(audit.roundoff_summary([check])['cells'],10*32**3)
        reduced[0,0,0,0]=start
        with self.assertRaisesRegex(ValueError,'Independent integration mismatch'):
            audit.integration(q,reduced)

    def test_mixed_scales_and_signs(self):
        g=np.random.default_rng(6023)
        q=np.zeros((10,64,64,64),dtype='f')
        q[0]=np.ldexp(g.uniform(-1,1,q.shape[1:]),g.integers(-75,3,q.shape[1:]))
        q[1]=1.
        expected=n.integrate(q,np.zeros(8))
        np.testing.assert_array_equal(audit.eight(q),expected)
        q[0,0,0,0]=np.nan
        with self.assertRaises(ValueError):
            audit.eight(q)

    def test_two_grid_constructions(self):
        x=image()
        q=np.repeat(np.repeat(np.repeat(x,2,axis=1),2,axis=2),2,axis=3)
        v=x[1:].sum((1,2,3),dtype='d')
        np.testing.assert_array_equal(audit.eight(q),n.integrate(q,v[1:]/v[0]))
        for k in n.ARMS:
            a,p=audit.inputs(x,k)
            torch.testing.assert_close(a,lock.array(x,k)[0],atol=2e-7,rtol=1.e-7)
            torch.testing.assert_close(p.T,lock.weight(x)[0],atol=1e-12,rtol=1.e-7)

    def test_scrambles_and_moves(self):
        x=image()
        edits=probe.trials(x,138)
        other=audit.variants(x,138)
        for name in edits:
            np.testing.assert_array_equal(edits[name],other[name])
        self.assertFalse(np.array_equal(edits['all'],probe.trials(x,139)['all']))
        np.testing.assert_array_equal(x[1]>0,edits['support'][1]>0)
        with self.assertRaises(ValueError):
            probe.permute(x,np.zeros(n.CELLS,dtype=int))

    def test_signed_contribution_and_no_background(self):
        x=image()
        model=ensemble()[0]
        a,p=lock.array(x,'Near'),lock.weight(x)
        expected=model(a,p).item()
        field,bias,errors=probe.signed(model,a,p,expected)
        direct,independent,intercept=audit.direct(audit.inputs(x,'Near'),model.state_dict())
        self.assertLess(max(errors.values()),1.e-10)
        self.assertEqual(bias,intercept)
        self.assertAlmostEqual(expected,direct,places=8)
        self.assertTrue((field[x[1].ravel()==0]==0).all())
        np.testing.assert_allclose(field,independent.ravel(),atol=1.e-10)
        with self.assertRaises(ValueError):
            probe.signed(model,a,p,expected+.01)

    def test_case_archive_and_independent_inference(self):
        g=image()
        models={k:ensemble() for k in n.ARMS}
        src={k:lock.corrections(models[k],lock.array(g,k),lock.weight(g)) for k in n.ARMS}
        value=lock.compose({'J':[.25],'E':[0.,-.2,.5]},src)
        row=dict(i=0,accepted=True,origin=dict(center=report.CENTERS[0]),grid=np.eye(4).tolist())
        keys=('2','4','6')
        params={key:{k:[z.state_dict() for z in models[k]] for k in models} for key in keys}
        with TemporaryDirectory() as folder:
            out=Path(folder)
            receipt=probe.probe(out,0,models,row,g,src,value)
            log=digest(out/'000.json')
            args=(out,0,params,g,row,{key:value for key in keys},{key:src for key in keys},log)
            self.assertEqual(receipt,audit.verify_probe(*args))
            for label in ('support','all','axes'):
                self.assertLess(receipt['arms']['Set']['changes'][label]['worst'],1.e-6)
            self.assertEqual(receipt['arms']['Labels']['changes']['low']['absolute'],0.)
            self.assertGreater(receipt['arms']['Near']['changes']['support']['absolute'],1.e-8)
            with (out/'000.npz').open('ab') as f:
                f.write(b'changed')
            with self.assertRaises(ValueError):
                audit.verify_probe(*args)

    def test_intervals_and_controls(self):
        trials,checks,rows,values,cuts=experiment()
        results=report.measure(trials,50)
        shifts=report.stability(trials,checks,50)
        payload=dict(results=results,changes=shifts)
        verified=audit.metrics(rows,values,cuts,checks,payload,50)
        self.assertGreater(verified,500)
        self.assertEqual(shifts['overall']['models']['Set']['support']['estimate'],0.)
        self.assertGreater(shifts['overall']['models']['Near']['support']['estimate'],0.)
        criteria=report.interpret(payload,payload)
        self.assertFalse(criteria['external_validation'] or criteria['replace_application'])
        self.assertTrue(criteria['technical_comparison_required'])
        audit.gates(dict(first=payload,second=payload,criteria=criteria))
        criteria['replace_application']=True
        with self.assertRaises(ValueError):
            audit.gates(dict(first=payload,second=payload,criteria=criteria))
        bad=deepcopy(payload)
        bad['changes']['overall']['models']['Set']['support']['estimate']=.01
        with self.assertRaises(ValueError):
            audit.metrics(rows,values,cuts,checks,bad,50)

    def test_failing_exploratory_requirements(self):
        trials,*_=experiment()
        a=dict(results=report.measure(trials,40))
        b=deepcopy(a)
        for item in (a,b):
            for k in ('Near-Set','Near-Labels','Near-J'):
                r=item['results']['overall']['contrasts'][k]['joint']
                r.update(estimate=.22,ci=[.1,.3],valid=40,total=40)
        self.assertTrue(report.interpret(a,b)['ranking_and_support'])
        b['results']['overall']['contrasts']['Near-Labels']['joint']['estimate']=-.1
        self.assertFalse(report.interpret(a,b)['directions'])
        b=deepcopy(a)
        b['results']['overall']['contrasts']['Near-Set']['joint']['ci'][0]=0.
        self.assertFalse(report.interpret(a,b)['ranking_and_support'])
        b=deepcopy(a)
        b['results'][report.CENTERS[0]]['detail']['Near']['zero']['collapsed']=True
        self.assertFalse(report.interpret(a,b)['ranking_and_support'])
