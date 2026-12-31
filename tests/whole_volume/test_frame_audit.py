"""Synthetic negative controls for the packaged orientation and model comparison."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
import math

import numpy as np

from cortex.study import frame_audit as audit


def row(job):
    keys=('score','logit','signed','unrounded','calibrated','profile','tensor','mass')
    return dict(assignment=list(job),acquired=61,tissue=52,active=51,views=['original','tissue'],
                errors={k:0. for k in keys})


def measurement():
    expl=SimpleNamespace(raw=[.1,-.25,.2],probability=.47,called_ad=False,threshold=.54,
                         signed=np.zeros((64,64,64),'f'))
    image=np.zeros((3,4,5),'u1')
    image[2,1,0]=10
    return dict(expl=expl,fields={'original':([2,1,0],image,image.astype('f'))},
                info=dict(cutoff=dict(near=False,minimum=0),members={'changes':0}),calibrated=0.)


class AuditTests(TestCase):
    def test_phantom_respects_repeat_screen_in_each_encoding(self):
        # Period 57 produced identical mirror sections in every direction.
        # Keep that input as a rejection control alongside the valid one.
        for period, expected in [(57,['repeated']), (149,[])]:
            v,_ = audit.generated(period)
            for axis,rotation,encoding in [(0,5,0),(1,6,1),(2,4,2),(2,7,3)]:
                with self.subTest(period=period,axis=axis,encoding=encoding):
                    basis = audit.fx.rotations(axis)[rotation]
                    raw,m,meta = audit.dicom_io.read_scan(audit.fx.encode(v,basis,encoding))
                    self.assertEqual(meta['inspection'],expected)
                    if expected:
                        with self.assertRaisesRegex(ValueError,'Geometry or sequence'):
                            audit.fx.verify_pixels(v,basis,raw,m,meta)
                    else:
                        audit.fx.verify_pixels(v,basis,raw,m,meta)

    def test_complete_aggregation(self):
        outputs=[[row(job) for job in jobs] for jobs in audit.fx.schedule()]
        outputs[0][0]['errors']['profile']=9.e-7
        del outputs[-1][-1]['views'][1]
        result=audit.summary(outputs)
        overall=result['overall']
        self.assertEqual(overall['records'],96)
        self.assertEqual(overall['tissue'],4992)
        self.assertEqual(overall['overlays'],dict(original=96,foreground=0,tissue=95))
        self.assertEqual(result['maximum']['profile'],9.e-7)
        for group in result['axes'].values():
            self.assertEqual(group['active'],32*51)
        for group in result['formats'].values():
            self.assertEqual(group['records'],24)

    def test_no_missing_or_duplicated_trials(self):
        rows=[[row(job) for job in jobs] for jobs in audit.fx.schedule()]
        for incorrect in [rows[:-1],rows[::-1],rows[:-1]+[rows[0]],rows[:31]+[rows[31][:-1]]]:
            with self.assertRaises(ValueError):
                audit.summary(incorrect)
        for bad in [dict(tissue=62),dict(views=['tissue']),dict(views=['original']*2),
                    dict(active=53),dict(acquired=-3),dict(views=['original','unrelated'])]:
            copy=deepcopy(rows)
            copy[31][2].update(bad)
            with self.assertRaises(ValueError):
                audit.summary(copy)
        for val in [float('nan'),-1.e-9,1.001e-6,float('inf')]:
            copy=deepcopy(rows)
            copy[2][1]['errors']['signed']=val
            with self.assertRaises(ValueError):
                audit.summary(copy)

    def test_score_and_class(self):
        a=measurement()
        self.assertEqual(audit.comparisons(a,deepcopy(a))['signed'],0.)
        for key,val in [('raw',[.1,-.25,.20001]),('probability',.49),('threshold',.47),
                        ('called_ad',True),('signed',np.ones((64,64,64)))]:
            b=deepcopy(a)
            setattr(b['expl'],key,val)
            with self.assertRaises(ValueError):
                audit.comparisons(a,b)

    def test_bad_overlays_and_counts(self):
        ref=measurement()
        for field in range(5):
            obj=deepcopy(ref)
            if field==0:
                obj['fields']['original'][0][0]-=1
            if field==1:
                obj['fields']['original'][1][2,1,0]+=1
            if field==2:
                obj['fields']={}
            if field==3:
                obj['info']['cutoff']['minimum']=1
            if field==4:
                obj['info']['members']['changes']=1
            with self.assertRaises(ValueError):
                audit.comparisons(ref,obj)

    def test_absent_map_is_absent(self):
        self.assertEqual(audit.field_pair({},None,None,{}),{})
        with self.assertRaises(ValueError):
            audit.field_pair({},None,None,dict(views=[]))
        peak,view,raw=measurement()['fields']['original']
        for p,image in [([0,0,0],view),(peak,view.astype('f'))]:
            with self.assertRaises(ValueError):
                audit.field_pair(dict(peak=p),image,raw,{})
        z=audit.field_pair(dict(peak=peak),view,raw,{})
        self.assertEqual(set(z),{'original'})
        with self.assertRaises(ValueError):
            audit.field_pair(dict(peak=peak),view,raw,dict(unavailable=True))

    def test_exact_fields_check_dtype_and_bits(self):
        a=np.zeros((7,5),'f')
        self.assertTrue(audit.exact(a,a.copy()))
        self.assertFalse(audit.exact(a,a.T))
        self.assertFalse(audit.exact(a,-a))
        self.assertFalse(audit.exact(a,a.astype('d')))

    def test_sensitive_plane_order(self):
        pixels=np.array([0,7,4])
        shares=np.array([0.,.45,.55])
        profile=dict(pixels=[4,7,0],shares=[.55,.45,0.],active=2,brain=2,acquired=3)
        self.assertEqual(audit.profiles(dict(profile=profile),pixels,shares,-1),(0.,2))
        for alt in [dict(pixels=[0,4,7]),dict(shares=[.53,.47,0]),dict(brain=1),dict(acquired=2),
                    dict(shares=[.55,.45,1.e-11])]:
            with self.assertRaises(ValueError):
                audit.profiles(dict(profile=dict(profile,**alt)),pixels,shares,-1)
        with self.assertRaises(ValueError):
            audit.profiles({},pixels,shares,1)
        self.assertEqual(audit.profiles({},pixels,shares*0.,1),(0.,0))

    def test_threshold_and_guard(self):
        net=SimpleNamespace(slope=1.,offset=0.,threshold=.5)
        card=dict(endpoints=[-.12,0.,.08],guards=[[v-.001,v+.001] for v in [-.12,0.,.08]])
        for z,near,n in [(-.13,False,0),(-.1,False,2),(0.,True,None),(.04,False,1),(.1,False,0)]:
            p=1./(1.+math.exp(-z))
            item=SimpleNamespace(raw=[z]*3,called_ad=z>=0,probability=p,threshold=.5,layer=(16,)*3)
            self.assertLess(audit.calibrated(net,item),1.e-12)
            d=dict(members=dict(low=p,high=p,changes=0),cutoff=dict(near=near,minimum=n))
            audit.check_cutoff(net,item,d,card)
            d['members']['changes']=1
            with self.assertRaises(ValueError):
                audit.check_cutoff(net,item,d,card)

    def test_protect_records(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'record.json'
            audit.save(path,dict(errors=0))
            audit.save(path,dict(errors=0))
            with self.assertRaises(ValueError):
                audit.save(path,dict(errors=1))
            link=Path(tmp)/'other.json'
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                audit.save(link,dict(errors=0))
            with self.assertRaises(ValueError):
                audit.digest(link)
            with self.assertRaises(ValueError):
                audit.volume(Path(tmp),0,dict(split='val'))

    def test_manifest(self):
        with TemporaryDirectory() as tmp:
            # The package path comes from the resolved interpreter path. macOS
            # may give TemporaryDirectory an aliased parent directory.
            base=Path(tmp).resolve()
            rows=[]
            for k in ['weights/release.json','weights/candidate.pt','atlas/synthseg-2.0.onnx',
                      'fine/synthseg2pc_only.onnx','intervention.py','series_menu.py']+[f'file{i}.py' for i in range(29)]:
                out=base/'cortex'/k
                out.parent.mkdir(parents=True,exist_ok=True)
                out.write_text('synthetic')
                rows.append(audit.digest(out)+'  '+k+'\n')
            manifest=base/'CORTEX-SHA256.txt'
            manifest.write_text(''.join(rows))
            self.assertEqual(len(audit.components(base)),35)
            for extra in [rows[0],audit.digest(out)+'  ../test\n']:
                manifest.write_text(''.join(rows)+extra)
                with self.assertRaises(ValueError):
                    audit.components(base)
            manifest.write_text(''.join(rows))
            out.write_text('changed')
            with self.assertRaises(ValueError):
                audit.components(base)
