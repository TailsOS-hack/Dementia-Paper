"""Exercise first-choice accounting on synthetic multi-series DICOM exports.

Only the header and pixel gates are under test. Integer ramps have no brain
anatomy. Intercept at the exact boundary to segmentation without running it.
"""
from copy import deepcopy
from itertools import permutations
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from pydicom.uid import generate_uid

from cortex import dicom_io, scene
from cortex.study.arrival_audit import Referral, Review, Observation, evaluate
from test_series_scope import bundle, manufactured


def materials():
    ordinary = manufactured(64)
    thick, post = deepcopy(ordinary), deepcopy(ordinary)
    for j, d in enumerate([ordinary, thick, post]):
        d.SeriesInstanceUID = generate_uid()
        d.file_meta.MediaStorageSOPInstanceUID = d.SOPInstanceUID = generate_uid()
        d.SeriesDescription = 'PRIVATE-FREE-TEXT'
        d.PatientName = 'PRIVATE-NAME'
        pixels = np.frombuffer(d.PixelData, '<u2') + np.uint16(1000 * j)
        d.PixelData = pixels.astype('<u2').tobytes()
    thick.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].SliceThickness = 5.
    post.ContrastBolusAgent = 'SIMULATED'
    return ordinary, thick, post


class MixedSeries(TestCase):
    def test_every_choice_and_file_order(self):
        items = materials()
        flags = [[], ['thickness'], ['contrast']]
        roster, reviews, observations = [], [], []
        for order in permutations(range(3)):
            payload = bundle([items[j] for j in order])
            with self.assertRaises(dicom_io.SeriesSelectionRequired) as result:
                scene.build(payload)
            menu = result.exception.choices
            self.assertEqual(len(menu), 3)
            self.assertNotIn('PRIVATE', repr(menu))
            self.assertTrue(all(item['slices'] == 64 and item['sequence'] == 'T1' for item in menu))
            for position, choice in enumerate(menu, start=1):
                j = order[position - 1]
                with patch.object(scene, 'isolate', side_effect=RuntimeError('test boundary')) as anatomy, \
                        patch.object(scene, 'scores') as score:
                    meta, images = scene.decode(scene.build(payload, choice['id']))
                self.assertNotIn('PRIVATE', repr(meta))
                self.assertEqual(meta['source']['inspection'], flags[j])
                self.assertEqual(images['original'].shape, (64, 70, 68))
                self.assertFalse(meta['analysis'] or meta['anatomy'] or meta['heat'])
                score.assert_not_called()
                raw, _, _ = dicom_io.read_scan(payload, choice['id'])
                self.assertEqual(float(raw.min()), 1000. * j)
                if j == 0:
                    anatomy.assert_called_once()
                    np.testing.assert_array_equal(anatomy.call_args.args[0], raw)
                else:
                    anatomy.assert_not_called()
                # Each permutation and choice is an engineered test, never a new person.
                key = len(roster) + 1
                roster.append(Referral(key, 1, 'challenge', 3))
                for ordinal, index in enumerate(order, start=1):
                    code = 'yes' if index == 0 else 'no'
                    reviews.append(Review(key, ordinal, code, code))
                state = 'after_entry_stop' if anatomy.called else 'inspection_only'
                observations.append(Observation(key, state, position))
        summary, = evaluate(roster, reviews, observations)
        self.assertEqual(summary['planned'], 18)
        self.assertEqual(summary['events']['anatomy']['suitable'], 6)
        self.assertEqual(summary['events']['anatomy']['unsuitable'], 0)
        self.assertEqual(summary['states']['inspection_only'], 12)
        self.assertEqual(summary['events']['shown']['verified_events'], 0)
