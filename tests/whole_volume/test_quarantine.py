"""No clinical inputs. The three inventories may share numeric offsets."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from cortex.study import (quarantine as q, competing_score as score, competing_check as check,
                          competing_prepare as prep)


def sample():
    out = []
    for i, (center, pos) in enumerate([('Besga', 9), ('CLB', 9), ('COB', 0), ('COB', 10)]):
        item = dict(i=i, origin=dict(center=center, index=pos, issues=[], y=i % 2))
        if i == 3:
            item.update(accepted=False, stage='anatomy', failure='Prior rejection')
        else:
            item.update(accepted=True, tensor='synthetic', ratios=[.4, .6])
        out.append(item)
    return out


def times():
    historical, revised = {}, {}
    for c in score.stats.CENTERS:
        ad, cn = (score.EXPECTED[c, group] for group in ('AD', 'CN'))
        rule = dict(threshold=.5, tp=ad-4, fn=3, fp=4, tn=cn-6,
                    ad=ad, cn=cn, ad_failures=1, cn_failures=2)
        historical[c] = dict(detail=dict(P1=dict(threshold=rule)))
        revised[c] = dict(groups=dict(AD=dict(flagged=ad-4, below=3, missing=1, planned=ad),
                                      CN=dict(flagged=4, below=cn-6, missing=2, planned=cn)))
    return dict(centers=revised), dict(results=historical)


class Exclusion(TestCase):
    def test_exclusion_preserves_prior_and_other_collection(self):
        earlier = sample()
        before = deepcopy(earlier)
        revised = q.project(earlier, {9, 10})
        self.assertEqual(earlier, before)
        self.assertEqual(len(revised), len(earlier))
        self.assertEqual(revised[0], earlier[0])
        self.assertFalse(revised[1]['accepted'])
        self.assertNotIn('tensor', revised[1])
        self.assertNotIn('ratios', revised[1])
        self.assertEqual(revised[2:], earlier[2:])
        self.assertEqual(q.losses(revised), {('CLB', 'AD'): 1})

    def test_unverified_review_precedes_inputs(self):
        with patch.object(q, 'verified', side_effect=ValueError), patch.object(q.prep, 'validate') as f:
            with self.assertRaises(ValueError):
                q.records(Path('.'))
            f.assert_not_called()

    def test_invalid_order_and_leakage(self):
        for i, patch_row in [(0, dict(i=2)), (1, dict(accepted=None)),
                              (2, dict(origin=dict(center='other', index=0))),
                              (3, dict(tensor='changed'))]:
            rows = sample()
            rows[i].update(**patch_row)
            with self.assertRaises(ValueError):
                q.project(rows, {9, 10})

    def test_review_cannot_change_between_checks(self):
        blocks = [frozenset({0})]*3
        with patch.object(q, 'signature', side_effect=[1, 2]), \
                patch.object(q.review, 'verified', return_value=blocks):
            with self.assertRaises(ValueError):
                q.verified(Path('.'))

    def test_bad_offset(self):
        for i, bad in [(0, 404), (1, 115), (2, 68), (1, -1), (0, True)]:
            blocks = [frozenset()]*3
            blocks[i] = frozenset({bad})
            with patch.object(q, 'signature', return_value=1), \
                    patch.object(q.review, 'verified', return_value=blocks):
                with self.assertRaises(ValueError):
                    q.verified(Path('.'))

    def test_competing_exclusions_precede_segmentation(self):
        links = [(dict(index=i, center='CLB'), dict(issues=v, previous=i == 0,
                  digest='file', pixel='array', receipt='proof'))
                 for i, v in enumerate([['duplicate'], [], []])]
        for bad in ({0, 3}, {1}):
            with self.assertRaises(ValueError):
                q.competing(links, bad)
        cases = q.competing(links, {0, 1})
        self.assertEqual([c['issues'] for c in cases], [['duplicate'], [q.REASON], []])
        for origin in cases[:2]:
            with patch.object(prep.scan, 'analyze') as call:
                self.assertIsNone(prep.prepare_one(Path('.'), origin)[0])
                call.assert_not_called()
        self.assertEqual(links[1][1]['issues'], [])

    def test_independent_lookup_uses_archive(self):
        entries = [dict(source=s, pixel=p, store=k, index=7)
                   for k, (s, p) in enumerate([('a', 'x'), ('b', 'y'), ('c', 'x')])]
        with patch.object(check, 'read', return_value=dict(records=entries)), \
                patch.object(check.check, 'verified', return_value=[{7}, set(), {7}]):
            self.assertEqual(check.held_archives(Path('.'),{'a','b','c'}), {'a', 'c'})
            entries[1]['pixel'] = 'x'
            with self.assertRaises(ValueError):
                check.held_archives(Path('.'),{'a','b','c'})

    def test_historical_agreement(self):
        summary, old = times()
        score.compare(summary, old, .5, Counter())
        current = summary['centers']['COB']['groups']['CN']
        current.update(missing=3, flagged=3)
        changed = Counter({('COB', 'CN'): 1})
        score.compare(summary, old, .5, changed)
        for wrong in [Counter(), Counter({('COB', 'AD'): 1}), Counter({('COB', 'CN'): 2})]:
            with self.assertRaises(ValueError):
                score.compare(summary, old, .5, wrong)
        with self.assertRaises(ValueError):
            score.compare(summary, old, .6, changed)
        current.update(flagged=5, below=current['below']-2)
        with self.assertRaises(ValueError):
            score.compare(summary, old, .5, changed)
