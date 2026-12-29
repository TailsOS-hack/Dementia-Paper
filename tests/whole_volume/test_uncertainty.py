"""Synthetic comparisons only. No source images or private study files."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import struct
import unittest
from unittest.mock import patch

from cortex.study import (uncertainty_audit as replay, uncertainty_report as study,
                          uncertainty_sets as rule)


def fake(full=False, seed=1142):
    """Artificial scores and technical failures. Fitting and calibration groups differ."""
    records, raw = [], []
    rnd = random.Random(seed)
    for j, site in enumerate(study.CENTERS):
        ix = 0
        for y, n in enumerate(study.COUNTS[site] if full else (11, 13)):
            for u in range(n):
                i = len(records)
                have = j == 0 or u % 10 != 2
                records.append(dict(i=i, accepted=have,
                                    origin=dict(center=site, index=ix, y=y)))
                ix += 1
                scores = {}
                for mask in range(1, 8):
                    if mask & 1 << j:
                        continue
                    value = {}
                    for kind in study.seal.ALL_KINDS:
                        if not have and kind != 'T_all':
                            continue
                        width = 3 if kind in ('A', 'B', 'E', 'V') else 1
                        z = (2*y - 1)*(j-1) + mask/2
                        if kind == 'A':
                            sample = [0.]*3
                        elif kind == 'V':
                            sample = [z+rnd.randint(-1, 1) for _ in range(width)]
                        elif kind == 'B':
                            sample = [float(y)]*3
                        else:
                            sample = [rnd.normalvariate(z, 1.) for _ in range(width)]
                        if width == 3:
                            sample = [struct.unpack('f', struct.pack('f', x))[0] for x in sample]
                        value[kind] = sample
                    scores[str(mask)] = value
                raw.append(scores)
    return records, raw


class RankTests(unittest.TestCase):
    def test_integer_boundary(self):
        self.assertEqual(rule.position(8, 10), 0)
        self.assertEqual(rule.position(9, 10), 1)
        self.assertEqual(rule.position(11, 5), 0)
        self.assertEqual(rule.position(19, 5), 1)
        self.assertEqual(rule.position(19, 20), 4)
        self.assertEqual(rule.position(107, 10), 10)
        for n, pct in [(0, 10), (1001, 5), (-1, 20), (2, 0), (5, None), (2., 5), (10, True)]:
            with self.assertRaises(ValueError):
                rule.position(n, pct)

    def test_boundary_and_four_outcomes(self):
        c = [4.]*9
        a = [6.]*9
        z = [3, 4, 5, 6, 7, None]
        self.assertEqual(rule.prediction_sets([c, a], z, 10), (1, 1, 0, 2, 2, None))
        self.assertEqual(rule.prediction_sets([a, c], z, 10), (1, 3, 3, 3, 2, None))
        self.assertEqual(rule.prediction_sets([a, c], z, 5), (3, 3, 3, 3, 3, None))
        self.assertEqual(rule.prediction_sets([c, c], [4], 10), (3,))

    def test_sign_exchange(self):
        c = list(range(32))
        a = list(range(10, 31))
        trial = [None, *range(-40, 40)]
        def reverse(x):
            return [None if v is None else -v for v in x]
        for pct in rule.ALLOWANCES:
            x = rule.prediction_sets((c, a), trial, pct)
            y = rule.prediction_sets((reverse(a), reverse(c)), reverse(trial), pct)
            self.assertEqual(tuple({1: 2, 2: 1}.get(k, k) for k in x), y)

    def test_exactly_on_critical_rank(self):
        sample = list(range(19))
        # Below 1 the AD label is excluded, including the exact rank 1/10.
        x = [0, math.nextafter(1., 0.), 1., math.nextafter(1., 2.)]
        sets = rule.prediction_sets([sample, sample], x, 10)
        self.assertEqual(sets, (1, 1, 3, 3))

    def test_bad_scores_and_empty_inputs(self):
        ok = [1.]*10
        for v in (True, math.inf, -math.inf, math.nan, 2**54, '1'):
            with self.assertRaises(ValueError):
                rule.prediction_sets([ok, ok], [v], 10)
            with self.assertRaises(ValueError):
                rule.prediction_sets([ok, ok+[v]], [1], 10)
        for value in ([ok], [ok, [1]*4], [ok, [None]*12], [ok, ok, ok], []):
            with self.assertRaises(ValueError):
                rule.prediction_sets(value, [1], 5)
        with self.assertRaises(ValueError):
            rule.prediction_sets([ok, ok], [], 10)

    def test_exhaustive_positions(self):
        # Compare against the entire set of distinct calibration choices.
        for n, m in product(range(1, 7), repeat=2):
            all_sets = list(combinations(range(n+m), n))
            for k in range(1, n+1):
                freq = Counter(row[k-1]-(k-1) for row in all_sets)
                for h in range(m+1):
                    want = Fraction(sum(v for i, v in freq.items() if i >= h), len(all_sets))
                    self.assertEqual(rule.upper(n, m, k, h), want)
                    self.assertEqual(replay.tail(n, m, k, h), want)

    def test_conservative_ties(self):
        for n, m in ((5, 4), (7, 5), (6, 6)):
            total = math.comb(n+m, n)
            for k in range(1, n+1):
                vals = [i//3 for i in range(n+m)]
                errors = [sum(q < vals[ix[k-1]] for i, q in enumerate(vals) if i not in ix)
                          for ix in combinations(range(n+m), n)]
                for v in range(m+1):
                    self.assertLessEqual(Fraction(sum(r >= v for r in errors), total),
                                         rule.upper(n, m, k, v))

    def test_upper_bounds_and_counts(self):
        self.assertEqual(rule.upper(5, 3, 0, 0), 1)
        self.assertEqual(rule.upper(5, 3, 0, 1), 0)
        self.assertEqual(rule.upper(12, 23, 1, 23), Fraction(1, math.comb(35, 12)))
        self.assertEqual(rule.upper(107, 75, 10, 46), replay.tail(107, 75, 10, 46))
        for data in [(0, 1, 0, 1), (3, 4, 4, 0), (10, 9, 2, 10),
                     (3, 4, -1, 1), (107, 75, 10, 46.), (12, 0, 1, 0)]:
            with self.assertRaises(ValueError):
                rule.upper(*data)

    def test_proportions_are_distinct(self):
        v = (None, None, 2, 1, 2, 0, 3)
        r = rule.class_summary(v, 1, 15, 12, 10, True)
        self.assertEqual((r['calibration_total'], r['calibration_scored']), (15, 12))
        self.assertEqual(r['availability']['rate'], 5/7)
        self.assertEqual(r['inclusion']['rate'], 3/5)
        self.assertEqual(r['conditional_error']['rate'], 1/3)
        self.assertEqual(r['wrong_singleton']['rate'], 1/7)
        self.assertEqual(r['unresolved']['rate'], 4/7)
        self.assertEqual(r['correct_singleton']['rate'], 2/7)
        self.assertEqual(r['reference_tail']['probability'], float(rule.upper(12, 5, 1, 2)))
        with self.assertRaises(ValueError):
            rule.class_summary(v, 1, 15, 12, 5, True)

    def test_no_unique_answer(self):
        r = rule.class_summary([3]*5, 0, 9, 8, 10, True)
        self.assertTrue(r['forced'])
        self.assertEqual(r['inclusion']['rate'], 1.)
        self.assertEqual(r['singleton']['rate'], 0.)
        self.assertIsNone(r['conditional_error']['rate'])
        self.assertIsNone(r['conditional_error']['ci'])
        a = rule.aggregate([r]*12, True)
        self.assertEqual(a['twelve_row_bound'], 1)
        self.assertEqual(a['conditional_error'],
                         dict(defined=0, minimum=None, maximum=None, mean=None))
        with self.assertRaises(ValueError):
            rule.class_summary([0]*5, 0, 9, 8, 10)

    def test_multi_order_accounting(self):
        one = [None, 2, 1, 1, 0, 0]
        two = [None, 2, 1, 2, 1, 3]
        observed = rule.agreement(one, two, 1)
        self.assertEqual(observed['total'], 6)
        for k in ('failed', 'opposed', 'both_unresolved', 'one_unresolved',
                  'same_wrong', 'same_correct'):
            self.assertEqual(observed[k]['numerator'], 1)
        self.assertEqual(observed, rule.agreement(two, one, 1))
        for other in ([None]*6, two[:-1], two[:-1]+[True], two[:-1]+[4]):
            with self.assertRaises(ValueError):
                rule.agreement(one, other, 1)

    def test_corrupted_pairs(self):
        for p in [(-1, 3), (6, 4), (0., 0), (False, 5)]:
            with self.assertRaises(ValueError):
                rule.proportion(*p)
        for pct in rule.ALLOWANCES:
            with self.assertRaises(ValueError):
                rule.class_summary([1, None, 2], 0, 10, 9, pct)
        with self.assertRaises(ValueError):
            rule.aggregate([], False)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.raw = fake(full=True)
        cls.doc = study.study(cls.rows, cls.raw)

    def test_complete_size_and_audit(self):
        d = json.loads(json.dumps(self.doc, allow_nan=False))
        self.assertEqual(len(self.rows), 281)
        self.assertEqual(replay.verify(self.rows, self.raw, d), {
            'class_rows': 180, 'paired_rows': 90, 'assignments': 8430})
        for group in study.CENTERS:
            self.assertEqual(tuple(d['sizes'][group]['total']), study.COUNTS[group])
        for k in rule.KINDS:
            for pct in rule.ALLOWANCES:
                v = d['models'][k][str(pct)]
                self.assertEqual(len(v['orders']), 6)
                self.assertEqual(len(v['agreement']), 3)
                self.assertEqual('smallest_tail' in v['aggregate'], k == 'V' and pct == 10)
                self.assertEqual(sum(b['total'] for r in v['orders']
                                     for b in r['classes'].values()), 562)
                for r in v['orders']:
                    self.assertEqual(set(study.CENTERS), {r[j] for j in
                                                          ('train', 'calibration', 'assessed')})
        text = json.dumps(d)
        for field in ('tensor', 'index', 'digest', 'origin', 'raw', 'margin',
                      'logits', 'subject', 'cutoff'):
            self.assertNotIn('"'+field+'":', text)

    def test_ambiguity_under_constant_scores(self):
        v = self.doc['models']['A']['10']['aggregate']
        self.assertEqual(v['inclusion']['minimum'], 1.)
        self.assertEqual(v['unresolved']['minimum'], 1.)
        self.assertEqual(v['correct_singleton']['maximum'], 0.)
        self.assertIsNone(v['conditional_error']['mean'])

    def test_perfect_ranking_still_keeps_failures(self):
        v = self.doc['models']['B']['10']['aggregate']
        self.assertEqual(v['inclusion']['minimum'], 1.)
        self.assertEqual(v['conditional_error']['maximum'], 0.)
        self.assertLess(v['correct_singleton']['minimum'], 1.)
        self.assertEqual(v['singleton'], v['availability'])

    def test_rank_shift_and_worse_transport(self):
        v = self.doc['models']['V']['10']['aggregate']
        self.assertLess(v['inclusion']['minimum'], .9)
        self.assertLess(v['twelve_row_bound'], 1.)
        self.assertGreater(v['wrong_singleton']['maximum'], 0.)

    def test_no_access_to_training_scores_or_target_labels(self):
        rows, raw = fake()
        ids, _ = study.roster(rows, raw)
        expected = study.values(ids['Besga'], rows, raw, 'COB', 'V')
        for i in ids['Besga']:
            del rows[i]['origin']['y']
        self.assertEqual(expected, study.values(ids['Besga'], rows, raw, 'COB', 'V'))
        with self.assertRaises(ValueError):
            study.values(ids['Besga'], rows, raw, 'Besga', 'V')
        with self.assertRaises(ValueError):
            study.values(ids['COB'], rows, raw, 'CLB', 'Q')

    def test_excluded_doubly_trained_fits_irrelevant(self):
        a, b = fake()
        before = study.study(a, b)
        for by_mask in b:
            for mask, classes in by_mask.items():
                if int(mask) in (3, 5, 6) and 'V' in classes:
                    classes['V'] = [900.]*3
        self.assertEqual(before, study.study(a, b))

    def test_swapped_order_cross_check(self):
        records, raw = fake()
        ids = sorted(range(len(records)), key=lambda i: i % 8)
        ordered = [dict(records[j], i=i) for i, j in enumerate(ids)]
        self.assertEqual(study.study(records, raw), study.study(ordered, [raw[i] for i in ids]))

    def test_duplicate_and_changed_roster(self):
        for name in ('index', 'group', 'number', 'status', 'truth', 'missing output',
                     'training score', 'hidden missing', 'precision', 'infinite', 'boolean'):
            rows, raw = fake()
            if name == 'index':
                rows[0]['origin']['index'] = rows[1]['origin']['index']
            if name == 'group':
                rows[0]['origin']['center'] = 'COB'
            if name == 'number':
                rows[0]['i'] = False
            if name == 'status':
                rows[0]['accepted'] = 1
            if name == 'truth':
                rows[0]['origin']['y'] = True
            if name == 'missing output':
                raw[0]['2'].pop('V')
            if name == 'training score':
                raw[0]['1'] = deepcopy(raw[0]['2'])
            if name == 'hidden missing':
                i = next(j for j, r in enumerate(rows) if not r['accepted'])
                raw[i]['1']['E'] = [1., 2., 3.]
            if name == 'precision':
                raw[0]['2']['V'][0] = 1./7
            if name == 'infinite':
                raw[0]['2']['E'][0] = math.inf
            if name == 'boolean':
                raw[0]['2']['J'][0] = True
            with self.subTest(name=name), self.assertRaises(ValueError):
                study.roster(rows, raw)

    def test_independent_audit_detects_corruption(self):
        for field in ('count', 'interval', 'rank', 'probability', 'agreements', 'aggregate',
                      'identical orders', 'missing direction', 'wrong source'):
            d = deepcopy(self.doc)
            v = d['models']['V']['10']
            t = v['orders'][0]['classes']['AD']
            if field == 'count':
                t['wrong'] += 1
            if field == 'interval':
                t['inclusion']['ci'][0] += .01
            if field == 'rank':
                t['k'] += 1
            if field == 'probability':
                t['reference_tail']['numerator'] += 1
            if field == 'agreements':
                v['agreement'][0]['classes']['AD']['same_wrong']['numerator'] += 1
            if field == 'aggregate':
                v['aggregate']['twelve_row_bound'] += .0001
            if field == 'identical orders':
                v['orders'][0] = deepcopy(v['orders'][1])
            if field == 'missing direction':
                v['orders'].pop()
            if field == 'wrong source':
                v['orders'][0]['train'] = v['orders'][0]['assessed']
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay.verify(self.rows, self.raw, d)

    def test_independent_views_and_weak_controls(self):
        self.assertEqual(replay.score([3., 5., 1.]), 3.)
        self.assertIsNone(replay.score(None))
        self.assertEqual(replay.score([3.]), 3.)
        with self.assertRaises(ValueError):
            replay.score([.1, .2, .3])
        with self.assertRaises(ValueError):
            replay.score([False])

    def test_repeat_mismatches(self):
        rows, logits = fake()
        a = dict(method={'training': 'same'}, calibrations={'A': 'x'})
        b = dict(controls='same', fits={'one': {'weights': 'a'}})
        first = (a, b, rows, logits)
        second = deepcopy(first)
        record = dict(scores_equal=True, calibrations_equal=True, n=1, identical=1)
        self.assertEqual(study.verify_pair(record, first, second), (rows, logits, logits))
        second[3][0]['2']['B'][0] += .5
        with self.assertRaises(ValueError):
            study.verify_pair(record, first, second)
        record['scores_equal'] = False
        self.assertNotEqual(*study.verify_pair(record, first, second)[1:])
        for name in ('training', 'control', 'weights', 'calibration'):
            trial = deepcopy(second)
            if name == 'training':
                trial[0]['method']['training'] = 'other'
            if name == 'control':
                trial[1]['controls'] = 'other'
            if name == 'weights':
                trial[1]['fits']['one']['weights'] = 'other'
            if name == 'calibration':
                trial[0]['calibrations']['A'] = 'other'
            with self.subTest(name=name), self.assertRaises(ValueError):
                study.verify_pair(record, first, trial)


class WorkflowTests(unittest.TestCase):
    @staticmethod
    def simulated(root, changed):
        """Supply already verified artificial logits at the model-loader boundary."""
        def put(key, data):
            p = root/key
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_text(json.dumps(data, allow_nan=False))
            return replay.file_hash(p)
        rows, raw = fake(full=True, seed=8007)
        for row in rows:
            row['origin']['age'] = 66
            if row['accepted']:
                row.update(brain_axes=[1, 2, 3], shape=[4, 5, 6], mass_error=0.)
            else:
                row['failure'] = 'simulated'
        put('center-development/index.json', {'records': rows})
        source = put('run/lock.json', {'artificial': True})
        for mode in ('raw', 'model'):
            put('center-copies/'+mode+'.json',
                dict(method={'test': mode}, aggregate={'review': 0}))
        copies, locks = {}, []
        for i, key in enumerate(('center-training', 'center-training-repeat')):
            output = deepcopy(raw)
            if i and changed:
                for row in output:
                    for mask in row:
                        if 'V' in row[mask]:
                            row[mask]['V'] = [0., 0., 0.]
            record = dict(method={'training': 'test'}, calibrations={'test': i if changed else 0},
                          outputs=put(key+'/omitted.json', output))
            locks.append(put(key+'/lock.json', record))
            (root/(key+'-selection.sha256')).write_text(locks[-1])
            fits = {str(k): {'weights': i if changed else 0} for k in range(84)}
            copies[key] = (record, dict(controls='test', fits=fits), rows, output)
        put('center-training/repeated.json', dict(
            n=84, controls=42, locks=locks, scores_equal=not changed,
            calibrations_equal=not changed, identical=0 if changed else 84))
        method = dict(lock=locks[0], pilot=source, repeats=10000,
                      code=replay.file_hash(Path(study.base.__file__)),
                      statistics=replay.file_hash(Path(study.stats.__file__)))
        put('center-training/results/clinical.json',
            dict(method=method, flow=study.base.flow(rows)))
        return copies

    def run_synthetic(self, changed):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            snapshots = self.simulated(root, changed)
            with patch.object(study.copies, 'version',
                              side_effect=lambda d, mode: {'test': mode}), \
                 patch.object(study.seal, 'verify',
                              side_effect=lambda d, folder: snapshots[folder.name]):
                study.run(root)
                out = root/'uncertainty-transfer'
                body = replay.load(out/'summary.json')
                self.assertIs(body['scores_equal'], not changed)
                self.assertIs(body['repeat_equal'], not changed)
                self.assertEqual(body['identical_fits'], 0 if changed else 84)
                self.assertIs((body['repeat'] is not None), changed)
                replay.run(root)
                self.assertEqual(replay.load(out/'audit.json')['primary']['assignments'], 8430)
                replay.run(root)
                report_file = out/'summary.json'
                original_report = report_file.read_bytes()
                report_file.write_text(json.dumps(dict(body, identical_fits=1)))
                with self.assertRaises(ValueError):
                    replay.evidence(root)
                report_file.write_bytes(original_report)
                check = root/'center-copies/model.json'
                original = replay.load(check)
                check.write_text(json.dumps(dict(original, aggregate={'review': 1})))
                with self.assertRaises(ValueError):
                    study.inputs(root)
                with self.assertRaises(ValueError):
                    replay.evidence(root)
                check.write_text(json.dumps(original))
                path = root/'center-training/repeated.json'
                path.write_text(json.dumps(dict(replay.load(path), locks=['x', 'y'])))
                with self.assertRaises(ValueError):
                    study.inputs(root)

    def test_mocked_repeat_identity(self):
        self.run_synthetic(False)

    def test_mocked_repeat_disagreement(self):
        self.run_synthetic(True)


if __name__ == '__main__':
    unittest.main()
