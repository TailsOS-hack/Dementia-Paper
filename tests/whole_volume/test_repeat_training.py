"""Synthetic training receipts. Timing must not hide a scientific change."""
import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cortex.study import repeat_training as verify


class TrainingReceipt(unittest.TestCase):
    def test_only_time_is_excluded(self):
        a = dict(seconds=.2,history=[{'loss':.22} for _ in range(36)],arm='G',training_ids=[0,1],
                 excluded_logits=[.888],model_hash='A')
        original = verify.normalized_record(a)
        self.assertEqual(original,verify.normalized_record({**a,'seconds':20.}))
        for k,v in (('model_hash','B'),('training_ids',[1,0]),('arm','H'),
                    ('excluded_logits',[.88800000001])):
            self.assertNotEqual(original,verify.normalized_record({**a,k:v}))
        b = copy.deepcopy(a)
        b['history'][14]['loss'] = .221
        self.assertNotEqual(original,verify.normalized_record(b))
        for k,v in (('history',a['history'][:-1]),('seconds',-1.),('seconds',math.nan)):
            with self.assertRaises(ValueError):
                verify.normalized_record({**a,k:v})
        self.assertEqual(a['seconds'],.2)

    def test_only_resolved_parent_fields_are_substituted(self):
        def receipt(code):
            return dict(method=dict(paired=code,methods={k:dict(p2=code,source='A') for k in 'IJ'}),
                        models={'I':{'thresholds':[.54]}})
        a,b = receipt('first'),receipt('second')
        transform = verify.normalize_parent
        x = transform(a,'i1','first','resolved')
        y = transform(b,'i1','second','resolved')
        self.assertEqual(x,y)
        self.assertEqual(a,receipt('first'))
        self.assertEqual(transform(a,'p2',None,None),a)
        b['method']['methods']['J']['source']='B'
        self.assertNotEqual(x,transform(b,'i1','second','resolved'))
        b['method']['methods']['J']['p2']='unrelated'
        with self.assertRaises(ValueError):
            transform(b,'i1','second','resolved')
        with self.assertRaises(ValueError):
            transform(a,'g1','first','resolved')

    def test_stops_at_broken_parent_and_preserves_failure(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a,b = folder/'runA',folder/'runB'
            out = folder/'reports'/'receipt.json'
            for path in (a,b):
                (path/'p2').mkdir(parents=True)
                (path/'p2/lock.json').write_text('{}')
            sample = dict(checkpoints=141,counts={'F':33},normalized='z',models='p',weights='q')
            with patch.object(verify,'check',side_effect=[sample,{**sample,'normalized':'changed'}]) as checked:
                with self.assertRaises(ValueError):
                    verify.compare(a,b,out,['p2','i1'])
                self.assertEqual(checked.call_count,2)
                receipt = verify.read(out)
                self.assertFalse(receipt['passed'])
                self.assertEqual(receipt['compared'],141)
                self.assertNotIn('i1',receipt['results'])
                with self.assertRaises(ValueError):
                    verify.compare(a,b,out,['p2'])
                self.assertEqual(checked.call_count,2)
