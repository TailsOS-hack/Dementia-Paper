"""Verify the exact age replay boundaries with artificial arrays only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cortex import anatomy,scan
from cortex.study import age_replay as replay
from cortex.study.cache import write_json
from cortex.study.overlap import read


def volume(i):
    data=np.zeros((12,8,9),np.uint8)
    data[1:-1,1:-1,1:-1]=1+i
    return data


def segment(image,spacing):
    labels=np.zeros_like(image)
    labels[image>0]=2
    return labels,anatomy.LABELS.copy(),'example field'


def generate(folder,n):
    target=replay.Store(folder)
    for i in range(n):
        target.capture(volume(i),1.)
    manifest=replay.inventory(folder)
    return replay.Store(folder,manifest)


class ExactFields(unittest.TestCase):
    def test_full_input_identity(self):
        x=volume(1)
        k=replay.key(x,1)
        self.assertEqual(replay.key(np.asfortranarray(x),1.),k)
        self.assertNotEqual(replay.key(x.reshape(12,9,8),1.),k)
        x[-1,-1,-1]=1
        self.assertNotEqual(replay.key(x,1.),k)
        for img,spacing in [(x,2),(x.astype('d'),1.),(x[:1],1.)]:
            with self.assertRaises(RuntimeError):
                replay.key(img,spacing)

    def test_fixed_blind_review(self):
        ids=[replay.key(volume(j),1.) for j in range(114)]
        self.assertEqual(replay.plan(ids),replay.plan(ids[::-1]))
        self.assertEqual(len(replay.plan(ids)),12)
        self.assertEqual(len(replay.plan(ids[:50])),5)
        self.assertEqual(len(replay.plan([])),0)
        with self.assertRaises(RuntimeError):
            replay.plan(ids+ids)
        with self.assertRaises(RuntimeError):
            replay.plan(['name'])

    def test_rebuilt_when_required_and_never_reused_on_wrong_array(self):
        with TemporaryDirectory() as base,patch.object(anatomy,'segment',side_effect=segment) as predict:
            obj=generate(Path(base),14)
            self.assertEqual(predict.call_count,14)
            for i in range(14):
                result=obj.replay(volume(i),1.)
                expected=segment(volume(i),1.)
                np.testing.assert_array_equal(result[0],expected[0])
                self.assertEqual(result[1:],expected[1:])
            self.assertEqual(predict.call_count,16)
            self.assertEqual(list(obj.records.values()).count('recomputed'),2)
            self.assertEqual(list(obj.records.values()).count('reused'),12)
            with self.assertRaises(RuntimeError):
                obj.replay(volume(14),1.)
            with self.assertRaises(RuntimeError):
                obj.replay(volume(0),1.)

    def test_fresh_segmentation_drift_and_edited_file(self):
        with TemporaryDirectory() as base,patch.object(anatomy,'segment',side_effect=segment) as predict:
            f=Path(base)
            obj=generate(f,1)
            img=volume(0)
            predict.side_effect=lambda x,s:(segment(x,s)[0]*2,anatomy.LABELS,'example field')
            with self.assertRaisesRegex(RuntimeError,'Fresh segmentation differs'):
                obj.replay(img,1.)
            predict.side_effect=ValueError('changed')
            with self.assertRaisesRegex(RuntimeError,'Fresh segmentation failed'):
                obj.replay(img,1.)
            next(f.glob('*.npy')).write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError,'changed anatomy array'):
                obj.replay(img,1.)

    def test_edited_receipt(self):
        with TemporaryDirectory() as base,patch.object(anatomy,'segment',side_effect=segment):
            root=Path(base)
            obj=generate(root,1)
            f=next(root.glob('*.json'))
            row=read(f)
            write_json(f,dict(row,description='different'))
            with self.assertRaisesRegex(RuntimeError,'Altered label-field receipt'):
                obj.replay(volume(0),1.)

    def test_failure_is_repeated(self):
        with TemporaryDirectory() as base,patch.object(anatomy,'segment',side_effect=ValueError('QC')) as f:
            path=Path(base)
            with self.assertRaisesRegex(ValueError,'QC'):
                replay.Store(path).capture(volume(0),1.)
            manifest=replay.inventory(path)
            with self.assertRaisesRegex(ValueError,'QC'):
                replay.Store(path,manifest).replay(volume(0),1.)
            self.assertEqual(f.call_count,2)
            f.side_effect=ValueError('new reason')
            with self.assertRaisesRegex(RuntimeError,'Different reason'):
                replay.Store(path,manifest).replay(volume(0),1.)
            f.side_effect=segment
            with self.assertRaisesRegex(RuntimeError,'Different outcome'):
                replay.Store(path,manifest).replay(volume(0),1.)

    def test_capture_from_restart_must_agree(self):
        with TemporaryDirectory() as base,patch.object(anatomy,'segment',side_effect=segment) as f:
            root=Path(base)
            generate(root,1)
            old=replay.inventory(root)
            self.assertEqual(generate(root,1).manifest,old)
            f.side_effect=lambda x,s:(segment(x,s)[0]*2,anatomy.LABELS,'example field')
            with self.assertRaisesRegex(RuntimeError,'Recomputed anatomy disagrees'):
                replay.Store(root).capture(volume(0),1.)
            self.assertEqual(replay.inventory(root),old)

    def test_restrict_and_restore(self):
        self.assertIs(scan.segment,anatomy.segment)
        with TemporaryDirectory() as base:
            root=Path(base)
            obj=replay.Store(root)
            with self.assertRaisesRegex(AssertionError,'abort'):
                with replay.calls(obj):
                    self.assertEqual(scan.segment,obj.capture)
                    with self.assertRaises(RuntimeError):
                        with replay.calls(obj):
                            self.fail('nested call')
                    raise AssertionError('abort')
            self.assertIs(scan.segment,anatomy.segment)
            for name in ['basel','stress','training','historical']:
                with self.assertRaises(RuntimeError):
                    replay.capture(root,name)
                with self.assertRaises(RuntimeError):
                    replay.replay(root,name,root)

    def test_serial_round_trip_restart_and_manifest_check(self):
        calls=[]
        def fake_score(root,names):
            self.assertEqual(names,['temple'])
            for i in range(12):
                scan.segment(volume(i),1.)
            calls.append('original')

        def fake_challenge(root,name,weights):
            f=root/'transfer'/name
            if not (f/'index.json').exists():
                f.mkdir(parents=True,exist_ok=True)
                for i in range(12):
                    scan.segment(volume(i),1.)
                write_json(f/'index.json',dict(n=12))
            calls.append('challenge')
            return [None]*12

        with TemporaryDirectory() as base,patch.object(anatomy,'segment',new=segment), \
                patch.object(scan,'segment',new=segment),patch.object(replay,'versions',return_value={'v':1}), \
                patch.object(replay,'g1_records',return_value=list(range(12))), \
                patch.object(replay.norm_score,'score',side_effect=fake_score), \
                patch.object(replay.transfer_challenge,'process',side_effect=fake_challenge), \
                patch.dict(replay.SOURCES,{'temple':12}):
            root=Path(base)
            replay.capture(root,'temple')
            replay.replay(root,'temple',root)
            replay.replay(root,'temple',root)
            self.assertEqual(calls,['original','challenge','challenge'])
            folder=root/replay.FOLDER/'temple'
            result=read(folder/'replay.json')
            self.assertEqual(result['counts'],dict(reused=10,recomputed=2,failed=0))
            write_json(folder/'manifest.json',dict(changed=True))
            with self.assertRaisesRegex(RuntimeError,'Changed archive'):
                replay.replay(root,'temple',root)
