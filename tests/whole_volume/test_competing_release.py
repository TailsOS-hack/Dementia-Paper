"""Invented sessions only. Nothing is fetched."""
from copy import deepcopy
import unittest

from cortex.study import competing_release as cr
from test_brainlat_release import mock_table


def sample():
    people, headers, rows = mock_table()
    people[0].update(group='FTD')
    return people, headers, rows


def record(name='a', verified=True):
    return dict(files=[name, name], verified=verified, pixel='pixel-'+name,
                real=False, axes=True, spacing=True, mm=True)


class CompetingRelease(unittest.TestCase):
    def test_keep_no_binary_target(self):
        table = sample()
        before = deepcopy(table)
        r, = cr.select(*table)
        self.assertEqual((r['center'], r['age'], r['sex']), ('COB', 60., 'F'))
        self.assertNotIn('y', r)
        self.assertEqual(before, table)
        self.assertEqual(cr.select(table[0], table[1], table[2][::-1]), [r])

    def test_groups_and_center(self):
        for group in ('CN', 'AD', 'PD', 'MCI', '', 'ftd'):
            p, h, m = sample()
            p[0]['group'] = group
            self.assertFalse(cr.select(p, h, m))
        p, h, m = sample()
        for row in m:
            for k in ('old_path', 'old_filename'):
                row[k] = row[k].replace('COB', 'MXB')
        self.assertFalse(cr.select(p, h, m))

    def test_no_imputation(self):
        p, h, m = sample()
        p[0].update(age='', sex='')
        a, = cr.select(p, h, m)
        self.assertIsNone(a['age'])
        self.assertIsNone(a['sex'])

    def test_stop_on_inconsistent_metadata(self):
        for target, key, value in ((0, 'age', 'nan'), (0, 'sex', 'unknown'),
                                   (1, 'MRAcquisitionType', '2D'), (1, 'session_id', 'ses-2'),
                                   (1, 'Manufacturer', 'new'), (2, 'old_filename', 'other'),
                                   (2, 'new_filename', '../T1w.nii.gz')):
            table = sample()
            table[target][-1][key] = value
            with self.assertRaises(ValueError):
                cr.select(*table)
        p, h, m = sample()
        with self.assertRaises(ValueError):
            cr.select(p, h[:1], m[:1])

    def test_duplicate_detection_across_datasets(self):
        images = [record(k) for k in 'abcdefgh']
        images[1]['pixel'] = images[0]['pixel']
        images[2]['pixel'] = 'old'
        images[3]['files'] = ['other', 'prior']
        images[4]['files'] = ['ref']
        images[5]['pixel'] = 'pixel-first'
        images[6].update(verified=False, pixel=None, real=True)
        previous = [record('first'), record('ref', False)]
        flags, hits = cr.decisions(images, [('prior', 'old')], previous)
        self.assertEqual(flags, [['duplicate']]*6 + [['copies', 'component'], []])
        self.assertEqual(hits, [False, False, True, True, True, True, False, False])
        self.assertEqual(cr.decisions(images[::-1], [('prior', 'old')], previous),
                         (flags[::-1], hits[::-1]))

    def test_same_archive_alias_is_one_record(self):
        self.assertEqual(cr.decisions([record()], [], []), ([[]], [False]))
        self.assertEqual(cr.decisions([record('x'), record('x')], [], []),
                         ([['duplicate'], ['duplicate']], [False, False]))

    def test_release_cannot_change_binary_targets(self):
        self.assertEqual(cr.src.TARGETS, {'CN': 0, 'AD': 1})
        self.assertEqual(cr.src.SELECTED, tuple(cr.COHORT))
