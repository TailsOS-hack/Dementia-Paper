"""Warnings before selection must respect the actual imported order."""
from copy import deepcopy
import json
import logging
from itertools import permutations
from unittest import TestCase
from unittest.mock import patch

from pydicom.uid import generate_uid

from cortex import dicom_io, series_menu
from test_arrival_series import materials
from test_nominal_thickness import enhanced
from test_series_scope import bundle, ds, manufactured


def menu(data):
    try:
        dicom_io.read_scan(data)
    except dicom_io.SeriesSelectionRequired as exc:
        return series_menu.choices(data, exc.choices)
    raise AssertionError('Multiple series required')


class Preliminary(TestCase):
    def test_all_orders(self):
        objects = materials()
        for order in permutations(range(3)):
            data = bundle([objects[j] for j in order])
            with patch('pydicom.dataset.Dataset.pixel_array', new_callable=property,
                       create=True):
                values = menu(data)
            self.assertEqual([x['id'] for x in values], ['1', '2', '3'])
            self.assertEqual([x['hints'] for x in values],
                             [[[], ['thickness'], ['contrast']][j] for j in order])
            self.assertEqual([x['nominal'] for x in values], [[1, None, 1][j] for j in order])
            self.assertNotIn('PRIVATE', json.dumps(values))
            self.assertNotIn(str(objects[0].StudyInstanceUID), json.dumps(values))

    def test_last_frame_and_stack(self):
        d = enhanced([1.] * 63 + [None])
        last = d.PerFrameFunctionalGroupsSequence[-1]
        last.ContrastBolusUsageSequence = [ds(ContrastBolusAgentAdministered='YES')]
        other = manufactured(64)
        for i, frame in enumerate(other.PerFrameFunctionalGroupsSequence, start=1):
            frame.FrameContentSequence = [ds(StackID='ONE', InStackPositionNumber=i)]
        a, b = menu(bundle([d, other]))
        self.assertIn('contrast', a['hints'])
        self.assertIn('thickness', a['hints'])
        self.assertEqual(b['hints'], [])
        self.assertEqual(b['nominal'], 1.)

    def test_multiple_objects_in_one_series(self):
        a, b = manufactured(32), manufactured(64)
        last = deepcopy(a)
        last.file_meta.MediaStorageSOPInstanceUID = last.SOPInstanceUID = generate_uid()
        last.AcquisitionContrast = 'T2'
        last.ContrastBolusAgent = 'SECRET-AGENT'
        data = bundle([a, b, last])
        result = menu(data)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['sequence'], 'Mixed')
        self.assertIn('mixed', result[0]['hints'])
        self.assertIn('contrast', result[0]['hints'])
        self.assertEqual(result[1]['hints'], [])
        self.assertNotIn('SECRET', json.dumps(result))

    def test_small_or_processed(self):
        single = manufactured(1)
        recon = manufactured(64)
        recon.ImageType = ['DERIVED', 'SECONDARY', 'MPR']
        recon.MRAcquisitionType = '2D'
        a, b = menu(bundle([single, recon]))
        self.assertIn('extent', a['hints'])
        self.assertIn('derived', b['hints'])
        self.assertIn('processed', b['hints'])

    def test_last_instance_privacy_markers(self):
        for key, value in [('PatientIdentityRemoved', 'NO'),
                           ('RecognizableVisualFeatures', 'YES'),
                           ('BurnedInAnnotation', 'YES')]:
            a, b = manufactured(32), manufactured(64)
            last = deepcopy(a)
            last.file_meta.MediaStorageSOPInstanceUID = last.SOPInstanceUID = generate_uid()
            setattr(last, key, value)
            data = bundle([a, b, last])
            restricted, other = menu(data)
            self.assertEqual(restricted['hints'][0], 'privacy')
            self.assertNotIn('privacy', other['hints'])
            with self.assertRaises(dicom_io.DicomError):
                dicom_io.read_scan(data, restricted['id'])
            self.assertEqual(dicom_io.read_scan(data, other['id'])[0].shape[0], 64)

    def test_bounded_status(self):
        values = menu(bundle([manufactured(1) for _ in range(64)]))
        self.assertEqual(len(values), 64)
        for item in values:
            item['hints'] = list(series_menu.CHECKS) + ['privacy', 'extent', 'dimensions', 'mixed']
        result = series_menu._limit(values)
        self.assertLess(len(json.dumps(dict(choices=result))), 32768)
        with self.assertRaises(dicom_io.DicomError):
            series_menu._limit([{'label': 'a' * 36000}])

    def test_safe_fallback(self):
        data = bundle(materials())
        logger = logging.getLogger('pydicom')
        previous = list(logger.filters)
        with patch.object(series_menu, 'MAX_REVIEW_FRAMES', 1):
            limited = menu(data)
        with patch.object(series_menu, '_collect', side_effect=RuntimeError('SECRET')):
            other = menu(data)
        self.assertEqual(limited, other)
        self.assertEqual([x['hints'] for x in limited], [['unverified']] * 3)
        self.assertTrue(all(x['nominal'] is None for x in limited))
        self.assertNotIn('SECRET', json.dumps(other))
        self.assertEqual(list(logger.filters), previous)
        with self.assertRaises(dicom_io.DicomError):
            series_menu.choices(b'', limited)
        with self.assertRaises(dicom_io.DicomError):
            series_menu.choices(data, limited[:1])

    def test_index_must_match(self):
        data = bundle(materials())
        original = menu(data)
        for changed in (original[::-1], original[:2], [dict(x, rows=17) for x in original]):
            out = series_menu.choices(data, changed)
            self.assertTrue(all(x['hints'] == ['unverified'] for x in out))

    def test_agreement_with_independent_header_check(self):
        from cortex.study.phantom_menu import audit_row
        row = menu(bundle(materials()))[0]
        expected = (64, 70, 68, False, True, 1., 1.)
        self.assertEqual(audit_row(row, expected, 1), ('T1', (), 1.))
        for edit in (dict(sequence='private text'), dict(ordinal=9), dict(id='2'),
                     dict(columns=67), dict(label='wrong'), dict(spacing=[1, 1, float('inf')]),
                     dict(hints=['privacy']), dict(nominal=1.1), dict(hints=['thickness']),
                     dict(hints=['unverified']), dict(hints=['timing', 'timing'])):
            with self.assertRaises(ValueError):
                audit_row(dict(row, **edit), expected, 1)
