from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cortex.study import fit_inventory as inv


def demo():
    return dict(arm='D',seed=101,fold=1,seconds=8.,parameters=100,
                training_ids=[j for j in range(32) if j%4!=1],excluded_ids=list(range(1,32,4)),
                train_logits=[.4]*24,excluded_logits=[.8]*8,model_hash='placeholder',
                history=[dict(epoch=i,weighted_loss=0.5,augmented_accuracy=0.8) for i in range(1,37)])


def checked(row):
    return inv.verify(row,'D',(101,1,[1]),list(range(4))*8)


class Recount(unittest.TestCase):
    def test_schedule(self):
        totals = [sum(len(inv.schedule(study,a)) for a in arms)
                  for study,arms in inv.STUDIES.items()]
        self.assertEqual(totals,[90,141,66,66])
        self.assertEqual(inv.schedule('i1','I')['omit23_307'],(307,21,[2,3]))
        self.assertNotIn('refit_809',inv.schedule('p2','C'))
        self.assertNotIn('omit2_101',inv.schedule('p2','E'))
        self.assertNotIn('omit02_101',inv.schedule('run','E'))
        with self.assertRaises(ValueError):
            inv.schedule('i1','E')

    def test_timing_only(self):
        row = demo()
        for k in ['model_hash','parameters','history','train_logits','excluded_logits','seconds']:
            changed = deepcopy(row)
            if k=='seconds':
                changed[k] += 10
            if k=='parameters':
                changed[k] += 1
            if k=='history':
                changed[k][8]['weighted_loss'] = .501
            if k=='model_hash':
                changed[k] += 'x'
            if k.endswith('logits'):
                changed[k][0] += 1.e-14
            self.assertEqual(checked(row)==checked(changed),k=='seconds')

    def test_invalid_fits(self):
        row = demo()
        for field,value in [('seed',307),('fold',2),('seconds',0.),('arm','C'),
                             ('excluded_ids',list(range(8))),('training_ids',list(range(24))),
                             ('train_logits',[1.]*23),('excluded_logits',[float('nan')]*8),
                             ('history',row['history'][1:])]:
            with self.assertRaises(ValueError):
                checked(dict(row,**{field:value}))
        row['history'][4]['weighted_loss']=float('inf')
        with self.assertRaises(ValueError):
            checked(row)

    def test_checkpoint_pair(self):
        with TemporaryDirectory() as folder:
            a,b,c = [Path(folder)/x for x in 'abc']
            a.write_bytes(b'weights')
            b.write_bytes(b'weights')
            c.hardlink_to(a)
            seen = set()
            self.assertEqual(inv.compare([a,b],seen),inv.digest(b'weights'))
            with self.assertRaises(ValueError):
                inv.compare([a,c],set())
            with self.assertRaises(ValueError):
                inv.compare([b,a],seen)
            b.write_bytes(b'different')
            with self.assertRaises(ValueError):
                inv.compare([a,b],set())

    def test_receipt(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            (p/'lock.json').write_bytes(b'{}')
            (p/'lock.sha256').write_text(inv.digest(b'{}')+'\n')
            self.assertEqual(inv.lock(p),{})
            (p/'lock.json').write_bytes(b'{ }')
            with self.assertRaises(ValueError):
                inv.lock(p)
