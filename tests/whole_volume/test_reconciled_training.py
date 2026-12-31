"""Synthetic repeat checks for L17. No study data, devices or stored fits required."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from cortex.study import reconciled_train as train, reconciled_history as history
from test_center_training import roster
from test_group_risk import Example


def ready():
    rows = roster()
    for r in rows:
        o = r['origin']
        o['issues'] = []
        if o['center'] == 'CLB':
            o['index'] += 20
        if r['accepted']:
            r['tensor'] = 'example'
        else:
            r['failure'] = 'Example rejection'
    return rows


def features(records):
    return [dict(J=train.sample.shape_terms([r['ratios']])[0].tolist())
            if r['accepted'] else {} for r in records]


class Checks(TestCase):
    def test_expected_masks(self):
        plan = train.keys()
        self.assertEqual(Counter(k for k, _ in plan), {'fixed':84, 'adaptive':42})
        self.assertEqual(Counter(z[0] for _, z in plan), {i:18 for i in range(1, 8)})
        self.assertEqual({z[2] for _, z in plan}, {101,307,809})
        self.assertEqual({z[1] for name, z in plan if name == 'fixed'}, set('ABEV'))
        self.assertEqual({z[1] for name, z in plan if name == 'adaptive'}, set('EV'))
        self.assertEqual(len(set(plan)), 126)

    def test_membership(self):
        rows = ready()
        changed = train.q.project(rows, {4, 9})
        self.assertEqual(history.confirm_roster(rows, changed, {4, 9}), {16})
        for m in train.sample.SPLITS:
            ids = history.members(changed, m)
            self.assertEqual(ids, train.sample.partition(changed, m).tolist())
            self.assertNotIn(16, ids)
            self.assertEqual(4 in ids, bool(m & 1))
            self.assertEqual(28 in ids, bool(m & 4))
            self.assertEqual(history.members(rows,m) != ids, bool(m & 2))
        for m in (0,8,False,'1'):
            with self.assertRaises(ValueError):
                history.members(rows,m)

    def test_wrong_origin_or_tensor(self):
        rows = ready()
        for i, op in [(16,dict(tensor='forbidden')), (16,dict(accepted=True)), (0,dict(i=1)),
                      (0,dict(accepted=False)), (23,dict(failure='different'))]:
            revised = train.q.project(rows, {4})
            revised = deepcopy(revised)
            revised[i].update(**op)
            with self.assertRaises(ValueError):
                history.confirm_roster(rows, revised, {4})

    def test_separate_folders(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = train.folder(root, False)
            self.assertNotEqual(out, train.folder(root, True))
            out.mkdir(parents=True)
            (out/'adaptive').symlink_to(root)
            with self.assertRaises(ValueError):
                train.folder(root, False)

    def test_control_recalculation(self):
        rows = train.q.project(ready(), {4})
        fit = train.controls(SimpleNamespace(records=rows, features=features(rows)))
        train.check_controls(rows, fit)
        for m in train.sample.SPLITS:
            self.assertNotIn(16, fit[str(m)]['indices'])
        for key in ('indices','effective','model'):
            changed = deepcopy(fit)
            if key == 'model':
                changed['6'][key]['coef'][1] += .0001
            elif key == 'indices':
                changed['6'][key][0] = 16
            else:
                changed['6'][key] += 1
            with self.assertRaises(ValueError):
                train.check_controls(rows, changed)

    def test_state_checks_ignore_only_serialization_and_wall_time(self):
        tensor = torch.tensor([0.,.25])
        a = (dict(v=tensor),dict(model='one',history=[[1,1.,1]], seconds=3, indices=[0]))
        b = deepcopy(a)
        b[1].update(model='two',seconds=.2)
        self.assertEqual(history.check_same(a,b), dict(state=True,history=True,max_error=0.))
        b[1]['indices'][0] = 2
        b[0]['v'][0] = .5
        self.assertEqual(history.check_same(a,b), dict(state=False,history=False,max_error=.5))
        b[0]['v'] = tensor.double()
        with self.assertRaises(ValueError):
            history.check_same(a,b)

    def test_matched_initial_epoch_under_exclusion(self):
        old = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            rows = ready()
            rows[4]['accepted'] = False
            small = Example()
            small.records = rows
            key = 1, 'V', 101, 'cpu'
            _, a = train.base.fit_one(small,*key,epochs=2)
            _, b = train.adaptive.one(small,*key,epochs=2)
            train.align(a,b)
            self.assertNotIn(4, small.order)
            self.assertTrue(all(v == 4 for v in Counter(small.order).values()))
            before = deepcopy(b)
            small.signal[4].fill_(float('nan'))
            _, after = train.adaptive.one(small,*key,epochs=2)
            self.assertEqual(before['trace'],after['trace'])
            self.assertEqual(before['history'],after['history'])
            for op in [dict(indices=[1]),dict(history=[[1,.1,9],[2,.1,8]]),dict(trace=[])]:
                with self.assertRaises(ValueError):
                    train.align(a,dict(b,**op))
        finally:
            torch.set_num_threads(old)
