"""Artificial group predictions only, for the paired-tissue resolution experiment."""
from copy import deepcopy
from math import fsum
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

from cortex.study import temporal_lock as lock


def simulated():
    rows, regional, vraw = [], [], []
    for g in lock.groups.GROUPS:
        bit=lock.groups.group_key(g)
        for i in range(14):
            y=i%2
            usable=i>1
            rows.append(dict(i=len(rows),accepted=usable and i!=2,
                             origin=dict(center=g,y=y,index=i,age=60+i)))
            a,b={},{}
            for m in lock.groups.SPLITS:
                if bit&m:
                    continue
                offset = .02*m + i/20
                a[str(m)] = {k:[(y-.5)*.25+offset+seed/9000 for seed in lock.train.SEEDS]
                             for k in lock.cells.ARMS} if rows[-1]['accepted'] else {}
                b[str(m)] = {'V':[.02*j-.2+offset for j in range(3)]} if usable else {}
            regional.append(a)
            vraw.append(b)
    cuts={}
    for mask in lock.base.CALIBRATE:
        ids=lock.base.composition(rows,mask)
        scores=[vraw[i][str(m)].get('V') for i,m in ids]
        labels=[rows[i]['origin']['y'] for i,m in ids]
        cuts[str(mask)]=dict(source=ids,models={'V':lock.base.calibrate(labels,scores)})
    return rows,regional,vraw,dict(calibrations=cuts)


class TemporalLockTests(TestCase):
    def test_preserved_combination_precision(self):
        v=[1.031251, .199999973, -.0134166]
        z=[.19,-.3,.41]
        expected=.5*torch.tensor(v,dtype=torch.float32).mean().item()+.5*(fsum(z)/3.)
        self.assertEqual(lock.combine(v,z),expected)
        self.assertNotEqual(lock.combine(v,z),(fsum(v)+fsum(z))/6)
        self.assertEqual(lock.compose(v,{}),{'V':v})
        self.assertEqual(lock.compose(None,{}),{})
        with self.assertRaises(ValueError):
            lock.compose(None,{'Fine':z,'Coarse':z})
        for r in ({'Fine':z},{'Coarse':z,'Fine':[1.,0.]},
                  {'Fine':z,'Coarse':[0.,np.inf,3.]}):
            with self.assertRaises(ValueError):
                lock.compose(v,r)

    def test_calibration_and_unavailable_rule(self):
        src,raw,whole,prior=simulated()
        scores,cuts=lock.calibrated(src,raw,whole,prior)
        for k,v in cuts.items():
            classes=v['models']
            self.assertEqual(set(classes),set(lock.ARMS))
            self.assertEqual(classes['V'],prior['calibrations'][k]['models']['V'])
            self.assertEqual(classes['FullCoarse'],classes['FullFine'])
            self.assertEqual(classes['Fine'],classes['Coarse'])
            n=int(k).bit_count()
            self.assertEqual(classes['V']['available'],12*n)
            for name in ('FullFine','FullCoarse','Fine','Coarse'):
                self.assertEqual(classes[name]['available'],11*n)
                self.assertEqual(classes[name]['n'],14*n)
                self.assertIsNone(classes[name]['threshold'])
                self.assertIsNotNone(classes[name]['balanced'])
            for i,mask in v['source']:
                home=lock.groups.group_key(src[i]['origin']['center'])
                self.assertEqual(mask&home,0)
                self.assertEqual(mask|home,int(k))
        for i,row in enumerate(src):
            for key,score in scores[i].items():
                if i%14 in (0,1):
                    self.assertFalse(score)
                elif i%14==2:
                    self.assertEqual(set(score),{'V'})
                else:
                    self.assertEqual(set(score),set(lock.ARMS))

    def test_no_borrowing_own_group_or_wrong_v_fit(self):
        original=simulated()
        for action in ['omit','extra','new','v','map','weaker','order']:
            rows,local,vraw,old=deepcopy(original)
            if action=='omit':
                local[3].pop('2')
            elif action=='extra':
                local[3]['1']=local[3]['2']
            elif action=='new':
                local[2]=local[3]
            elif action=='v':
                del vraw[3]['2']['V']
            elif action=='map':
                old['calibrations']['7']['source'][0][1]=1
            elif action=='weaker':
                old['calibrations']['7']['models']['V']['balanced']=.323123
            else:
                rows[0],rows[2]=rows[2],rows[0]
            with self.subTest(fault=action),self.assertRaises(ValueError):
                lock.calibrated(rows,local,vraw,old)

    def test_repetitions_cannot_mix(self):
        for flag in (True,False):
            out,v=lock.destinations(Path('inert'),flag)
            self.assertEqual(out.name.endswith('repeat'),flag)
            self.assertEqual(v.name.endswith('repeat'),flag)
            with self.assertRaises(ValueError):
                lock.data_identity(Path('inert'),out,lock.destinations(Path('inert'),not flag)[1])
