"""L12. Asymmetric arrays without participants, DICOM attributes or predictions."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
from cortex.study import coverage_control as audit, coverage_replay as probe, coverage_experiment as exp
from cortex.study.cache import write_json


def field():
    rng = np.random.default_rng(3201)
    labels = np.zeros((17,18,19),np.uint8)
    labels[2:-2, 3:-3, 4:-4] = 7
    labels[7:-5, 6:-6, 4:-8] = 8
    raw = rng.uniform(0., 100., labels.shape).astype('f')*(labels!=0)
    return raw, labels


class ImageChanges(TestCase):
    def test_exact_threshold_faces(self):
        raw = np.random.default_rng(611).normal(size=(11,14,20)).astype('f')
        raw[:3] = .5
        raw[-1] = .03
        labels = np.zeros_like(raw,'u1')
        labels[3,:10,1:-1] = 1
        labels[4:8,5,5:10] = 8
        result = probe.borders(raw, labels)
        self.assertEqual(result[0], dict(first=3, areas=[180,5,5]))
        self.assertEqual(result[1], dict(first=9, areas=[0,0,5]))
        self.assertEqual(result, audit.border_values(raw, labels))
        self.assertEqual(probe.borders(raw*0, labels), [None]*6)
        keep = (slice(None),)*3
        measures = probe.observed(raw, labels, keep, {'mode':'clean'}, labels)
        self.assertTrue(measures['candidate'])
        self.assertFalse(measures['alert'])
        self.assertEqual(measures['agreement'], 1.)
        labels[3, 0, 2] = 0
        self.assertFalse(probe.observed(raw, labels, keep, {'mode':'clean'}, labels)['candidate'])
        self.assertIsNone(probe.observed(raw*0, labels, keep, {'mode':'clean'}, labels)['candidate'])

    def test_physical_coordinates_identical_both_variants(self):
        raw, labels = field()
        for rank in range(2):
            for axis in range(3):
                with self.subTest(axis=axis, rank=rank):
                    terms = [exp.inspect(raw, labels, rank, axis, mode) for mode in ('short','padded')]
                    a, b = terms
                    self.assertEqual(a[-1], 2*axis+(rank+axis)%2)
                    self.assertEqual(a[4]['depth'], b[4]['depth'])
                    self.assertEqual(a[4]['removed'], b[4]['removed'])
                    self.assertEqual(a[4]['prior'], 0)
                    self.assertLess(a[0].shape[axis], raw.shape[axis])
                    self.assertEqual(b[0].shape, raw.shape)
                    np.testing.assert_array_equal(a[0], b[0][b[3]])
                    np.testing.assert_array_equal(a[2], b[2][b[3]])
                    coords = np.argwhere(a[2])
                    np.testing.assert_array_equal(coords+a[1][:3,3], np.argwhere(b[2]))
                    self.assertEqual(a[4]['depth'], axis+3)
                    changed = a[1].copy()
                    changed[1,3] += 1
                    with self.assertRaises(ValueError):
                        audit.inspect_design(raw, labels, rank, a[0], changed, a[2], a[4], axis, 'short')
                    padded = b[0].copy()
                    padded.flat[0 if not b[4]['high'] else -1] = .1
                    with self.assertRaises(ValueError):
                        audit.inspect_design(raw, labels, rank, padded, b[1], b[2], b[4], axis, 'padded')

    def test_integer_percent_and_bad_inputs(self):
        label = np.ones((100,3,7), 'u1')
        self.assertEqual(probe.depth(label,0,True), dict(depth=1, original=2100, removed=21, prior=0))
        label[-1,0,0] = 0
        self.assertEqual(probe.depth(label,0,True)['depth'], 2)
        with self.assertRaises(ValueError):
            probe.depth(label*0, 0, False)
        single = np.zeros_like(label)
        single[0] = 2
        with self.assertRaises(ValueError):
            probe.depth(single, 0, False)
        with self.assertRaises(ValueError):
            probe.scenario(*field(), 32)
        with self.assertRaises(ValueError):
            probe.scenario(*field(), 2, axis=2, mode='clean')

    def test_overlap_new_labels_and_receipt_integrity(self):
        raw, labels = field()
        image, _, old, keep, data, region, direction = exp.inspect(raw, labels, 1, 0, 'padded')
        actual = old.copy()
        actual[-1, 4:7, 8] = 8
        actual[4, 5, 5] = 0
        actual[3, 6, 8] = 8
        actual[5, 3, 3] = 2
        q = probe.observed(image, old, keep, data, actual)
        self.assertEqual(q['padding'], 3)
        self.assertLess(q['agreement'], q['dice'])
        self.assertEqual(q['kept'], q['estimated'])
        self.assertEqual(q['overlap'], q['kept']-1)
        self.assertEqual(q['identical'], q['kept']-2)
        info = audit.audit(image, old, actual, region, direction, dict(metrics=q))
        self.assertFalse(info['fixed_warning'])
        self.assertEqual(audit.reconstruct(info['histogram'])['overlap'], q['overlap'])
        for key in ('agreement','dice','padding','at_cut','estimated'):
            bad = deepcopy(q)
            bad[key] += 1
            with self.assertRaises(ValueError):
                audit.audit(image, old, actual, region, direction, dict(metrics=bad))

    def test_preparation_failure_is_not_a_negative_call(self):
        raw, labels = field()
        image, grid, old, keep, data, _, _ = exp.inspect(raw, labels, 0, 2, 'short')
        with mock.patch.object(probe.scan,'isolate',side_effect=ValueError('Unusable intensity range')):
            answer, result = probe.process(image, grid, old, keep, data)
            self.assertIsNone(result)
            self.assertEqual(answer, dict(outcome='intensity', metrics=None))
        with mock.patch.object(probe.scan,'isolate',side_effect=ValueError('unknown')):
            with self.assertRaisesRegex(ValueError, 'unknown'):
                probe.process(image, grid, old, keep, data)
        fake = SimpleNamespace(original_labels=old)
        with mock.patch.object(probe.scan,'isolate',return_value=fake), mock.patch.object(
                probe.geometry,'prepare',return_value=SimpleNamespace(features=np.zeros(3))):
            result, _ = probe.process(image, grid, old, keep, data)
            self.assertEqual(result['outcome'], 'prepared')
            with self.assertRaisesRegex(ValueError,'Clean preparation'):
                probe.process(image, grid, old, keep, dict(mode='clean'), np.ones(3))

    def test_resumption(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'result.json'
            row = dict(key=dict(rank=0), data={'outcome':'prepared'})
            record = dict(**row, checksum=exp.checksum(row))
            write_json(path, record)
            self.assertEqual(exp.load(path, row['key']), row['data'])
            with self.assertRaises(ValueError):
                exp.load(path, dict(rank=1))
            record['data']['outcome'] = 'other'
            write_json(path, record)
            with self.assertRaises(ValueError):
                exp.load(path, row['key'])
