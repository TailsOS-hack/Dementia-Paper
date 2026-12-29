"""Lock and group-separation checks for the local profile comparison."""
from copy import deepcopy
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from cortex.study import center_sampling as split,local_training as train


def study():
    rows=[]
    values=[]
    rng=np.random.default_rng(67)
    for center in split.GROUPS:
        for j in range(16):
            i=len(rows)
            origin=dict(center=center,index=j,age=53.+2*j,y=j%2)
            rows.append(dict(i=i,accepted=j!=4,origin=origin))
            values.append(None if j==4 else rng.normal(scale=.01,size=61)+.004*(j%2))
    return rows,values


class OmissionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.data=study()
        cls.lock=train.train_all(cls.rows,cls.data)

    def test_membership_and_cuts(self):
        self.assertEqual(len(self.lock['models']),7)
        for r,raw in zip(self.rows,self.lock['raw'],strict=True):
            bit=split.group_key(r['origin']['center'])
            self.assertEqual(len(raw),3)
            for k,methods in raw.items():
                self.assertFalse(int(k)&bit)
                self.assertEqual(len(methods),4 if r['accepted'] else 0)
            cuts=self.lock['calibrations'][str(split.ALL^bit)]
            self.assertNotIn(r['i'],[i for i,_ in cuts['source']])
        for k,cut in self.lock['calibrations'].items():
            n=48 if k=='7' else 32
            self.assertEqual(len(cut['source']),n)
            for i,m in cut['source']:
                self.assertNotIn(i,self.lock['models'][str(m)]['indices'])
            for v in cut['models'].values():
                self.assertEqual(v['n'],n)
                self.assertEqual(v['available'],n//16*15)

    def test_wrong_receipts_or_alignment(self):
        raw=deepcopy(self.lock['raw'])
        raw[0]['7']={}
        with self.assertRaises(ValueError):
            train.calibrate(self.rows,raw)
        with self.assertRaises(ValueError):
            train.omitted(self.rows,self.data[:-1],self.lock['models'])
        models=deepcopy(self.lock['models'])
        models['2']['indices'].append(0)
        with self.assertRaises(ValueError):
            train.omitted(self.rows,self.data,models)
        bad=deepcopy(self.data)
        bad[4]=np.zeros(61)
        with self.assertRaises(ValueError):
            train.validate(self.rows,bad)

    def test_excluded_group_cannot_change_threshold(self):
        rows=deepcopy(self.rows)
        data=deepcopy(self.data)
        for i in range(16):
            rows[i]['origin'].update(age=85.,y=1-rows[i]['origin']['y'])
            if data[i] is not None:
                data[i]+=2.
        alt=train.train_all(rows,data)
        self.assertEqual(alt['calibrations']['6'],self.lock['calibrations']['6'])
        self.assertEqual(alt['models']['6'],self.lock['models']['6'])
        self.assertNotEqual(alt['raw'][0],self.lock['raw'][0])

    def test_different_seal_or_repeat_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            payload=dict(method={'test':True},**self.lock)
            receipt=root/(train.FOLDER+'-selection.sha256')
            path=root/train.FOLDER
            with patch.object(train,'version',return_value=payload['method']),patch.object(
                    train,'build',return_value=payload),patch('builtins.print'):
                train.run(root,False)
                receipt.write_bytes((path/'lock.sha256').read_bytes())
                with self.assertRaises(FileNotFoundError):
                    train.check(root)
                train.run(root,True)
                self.assertEqual(train.check(root),payload)
                with patch.object(train,'build',return_value=dict(payload,profiles=[])):
                    with self.assertRaises(ValueError):
                        train.run(root,True)
                receipt.write_text('changed')
                with self.assertRaises(ValueError):
                    train.check(root)
