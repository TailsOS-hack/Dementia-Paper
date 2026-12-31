"""Synthetic integrity-only intake. No new participant targets."""
from copy import deepcopy
from unittest import TestCase

from cortex.study import release_remainder as r
from test_brainlat_release import mock_table


def fixture(change=False):
    _, h, m = mock_table()
    if change:
        for key in ('old_path','old_filename'):
            m[0][key] = m[0][key].replace('sub-COB4_', 'sub-AAA1_')
    return m,h,{'sub-1/ses-1.zip':(100, '5'*64)}


class MemberInventory(TestCase):
    def test_additional_records_have_no_clinical_fields(self):
        for change in (False, True):
            m, h, o = fixture(change)
            rows = r.inventory(m[::-1], h[::-1], o)
            new, = r.partition(rows, [], [])
            self.assertEqual(new['index'],0)
            self.assertIs(new['prefix_difference'], change)
            self.assertEqual(set(new), {'index','key','archive','size','paths','members','prefix_difference'})
            self.assertEqual(rows, r.inventory(m, h, o))

    def test_ambiguous_prefix_cannot_enter_other_studies(self):
        rows = r.inventory(*fixture(True))
        for a,b in ((rows, []), ([], rows)):
            with self.assertRaises(ValueError):
                r.partition(rows, a, b)

    def test_repeated_or_unknown_previous_objects(self):
        rows = r.inventory(*fixture())
        self.assertEqual(r.partition(rows, rows, []), [])
        for collection in ((rows, rows, rows), ([], rows, []), (rows+rows, [], [])):
            with self.assertRaises(ValueError):
                r.partition(*collection)
        prior = deepcopy(rows)
        prior[0]['members'] = []
        with self.assertRaises(ValueError):
            r.partition(rows, [], prior)

    def test_altered_alias_or_member(self):
        for key, text in [('old_path','wrong/path'), ('old_filename','unlinked'),
                          ('new_path','../unlinked'), ('session_id','ses-3')]:
            m,h,o = fixture(True)
            m[0][key] = text
            with self.assertRaises(ValueError):
                r.inventory(m,h,o)
        for idx in (0,1):
            m,h,o = fixture(True)
            for key in ('old_path','old_filename'):
                m[idx][key] = m[idx][key].replace('_T1w.', '_T1wb.')
            with self.assertRaises(ValueError):
                r.inventory(m,h,o)
        m,h,o = fixture(True)
        with self.assertRaises(ValueError):
            r.inventory(m[:1],h[:1],o)
