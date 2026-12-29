"""No assessed group may supply a coefficient, scaling statistic or decision rule."""
from copy import deepcopy
import json
import unittest

import numpy as np

from cortex.study import grid_training as fit


def sample():
    rng=np.random.default_rng(411)
    rows,features,failures=[],[],[]
    for g,group in enumerate(fit.groups.GROUPS):
        for j in range(16):
            y=j%2
            matrix=rng.normal(size=(2,fit.head.WIDTH))
            matrix[:,0]+=y*1.8
            if group=='Besga':
                matrix[1]=matrix[0]
            problem=('upstream','both','native')[g] if j==5 else None
            origin=dict(center=group,age=54.+j*2+g,y=y,index=j)
            rows.append(dict(i=len(rows),accepted=problem!='upstream',origin=origin))
            failures.append(problem)
            features.append(None if problem else matrix)
    return rows,features,failures


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original,cls.features,cls.failures=sample()
        cls.rows=fit.subset(cls.original,cls.failures)
        cls.trained=fit.train_all(cls.rows,cls.features)

    def test_identity(self):
        model=self.trained
        self.assertEqual(model,json.loads(json.dumps(model,allow_nan=False)))
        self.assertEqual(model,fit.train_all(self.rows,self.features))
        self.assertEqual(sum(len(k['models']) for k in model['models'].values()),21)
        self.assertEqual(len(model['calibrations']),4)
        for item in model['calibrations'].values():
            n=len(item['source'])
            for estimate in item['models'].values():
                self.assertEqual((estimate['n'],estimate['available']),(n,15*n//16))

    def test_outer_calibration_exclusion(self):
        for group in fit.groups.GROUPS:
            mask=fit.groups.ALL ^ fit.groups.group_key(group)
            k=str(mask)
            rows,features=deepcopy(self.rows),deepcopy(self.features)
            for r,x in zip(rows,features,strict=True):
                if r['origin']['center']==group:
                    r['origin']['age']=91.
                    r['origin']['y']=1-r['origin']['y']
                    if x is not None:
                        x[:]=2.-x
            altered=fit.train_all(rows,features)
            self.assertEqual(altered['models'][k],self.trained['models'][k])
            self.assertEqual(altered['calibrations'][k],self.trained['calibrations'][k])
            for i,m in altered['calibrations'][k]['source']:
                self.assertNotEqual(rows[i]['origin']['center'],group)
                self.assertNotIn(i,altered['models'][str(m)]['indices'])
                self.assertTrue(all(rows[j]['origin']['center']!=group
                                    for j in altered['models'][str(m)]['indices']))

    def test_only_native_calibration(self):
        raw=deepcopy(self.trained['raw'])
        for r,t in zip(self.rows,raw,strict=True):
            if r['origin']['center']!='Besga':
                for entry in t.values():
                    for pair in entry.values():
                        pair[1]+=70.
        self.assertEqual(fit.calibrate(self.rows,raw),self.trained['calibrations'])

    def test_masks_and_views(self):
        for i,r in enumerate(self.rows):
            entry=self.trained['raw'][i]
            self.assertEqual(len(entry),3)
            bit=fit.groups.group_key(r['origin']['center'])
            for key,t in entry.items():
                self.assertFalse(bit&int(key))
                self.assertEqual(bool(t),r['accepted'])
                for kind in fit.head.METHODS:
                    for v in (0,1):
                        values=fit.score(entry,key,kind,v)
                        self.assertEqual(values,[t[kind][v]] if r['accepted'] else None)
        with self.assertRaises(ValueError):
            fit.score({},'1','Guard',2)

    def test_changed_assignment(self):
        bad=deepcopy(self.trained['raw'])
        bad[0]['7']={}
        with self.assertRaisesRegex(ValueError,'in-sample'):
            fit.calibrate(self.rows,bad)
        wrong=deepcopy(self.trained['models'])
        wrong['2']['indices'].append(0)
        with self.assertRaisesRegex(ValueError,'Inconsistent'):
            fit.omitted(self.rows,self.features,wrong)

    def test_missing_measurement(self):
        changed=deepcopy(self.features)
        changed[1]=None
        with self.assertRaisesRegex(ValueError,'measurements'):
            fit.validate(self.rows,changed)
        with self.assertRaisesRegex(ValueError,'denominator'):
            fit.subset(self.original,[None]*len(self.failures))
        bad=deepcopy(self.features)
        bad[0][1,4]+=1.e-12
        with self.assertRaisesRegex(ValueError,'measurements'):
            fit.validate(self.rows,bad)
