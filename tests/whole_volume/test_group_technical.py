"""Artificial evidence only. No access to clinical scans or volunteers."""
from copy import deepcopy
from itertools import combinations
from statistics import mean, stdev
from unittest import TestCase

from cortex.study import group_technical as study
from test_center_replay import repeated


def recipe(flag=True):
    item = dict(positive_minimum=flag, mean_preserved=True, ranking=True, coverage=True,
                both_classes=True)
    return {run: dict(criteria=item.copy()) for run in study.RUNS}


def technical(value=0.):
    def condition():
        return dict(analysis=dict(contrasts={'V-E': dict(relative=dict(estimate=value))}))
    return {mode: {k: dict(results=dict(E=dict(conditions={name: condition() for name in names})))
                   for k in study.RUNS}
            for mode, names in (('motion', study.EXPOSURES[1:]), ('harmony', ('across',)))}


def example(mode, fail=True):
    rows, rules, groups = repeated(mode, fail)
    reference = study.original.evaluate(rows, mode, groups, 71)
    combined = deepcopy(rows)
    for r in combined:
        if 'scores' in r:
            r['scores'].update({'Adaptive'+k:deepcopy(v) for k,v in r['scores'].items()})
    extended = {**rules, **{'Adaptive'+k:deepcopy(v) for k,v in rules.items()}}
    return combined, mode, groups, reference, extended


class TechnicalDrift(TestCase):
    def test_comparator_slots_and_signed_zero(self):
        for mode in ('motion', 'harmony'):
            for fail in (True, False):
                data = example(mode, fail)
                compared = study.comparison(*data, reps=71)
                for arm in ('E', 'V'):
                    self.assertEqual(compared['checks'][arm]['summaries'], 102)
                    details = compared['results'][arm]['conditions']
                    for name, c in details.items():
                        stats = c['analysis']['contrasts']['V-E']
                        self.assertEqual(stats['raw_drift']['estimate'], 0.)
                        item = stats['relative']
                        if name == 'within':
                            # One volunteer has valid later pairs but no usable first run.
                            self.assertIsNone(item['estimate'])
                            self.assertIsNone(item['ci'])
                            self.assertEqual(item['valid'], 0)
                        else:
                            self.assertEqual(item['estimate'], 0.)
                            self.assertTrue(item['constant'])

    def test_within_scanner_uses_one_first_run_for_each_contributor(self):
        # Restrict the synthetic roster to before the deliberately missing
        # run-one record. All pairs are used, but the SD uses one value per person.
        rows, rules, groups = repeated('harmony', n=6)
        data = study.original.evaluate(rows, 'harmony', groups, 71)
        verified = study.recount.technical(rows, data, 'harmony', rules, 71)
        self.assertEqual(verified['summaries'], 102)
        within = data['conditions']['within']
        self.assertEqual((within['contributing'], within['pairs']), (3, 45))
        for arm in ('E', 'V'):
            first, changes = [], []
            for indices in groups['within'].values():
                visits = [rows[i] for i in indices]
                self.assertEqual(visits[0]['run'], 1)
                raw = [v['scores'][arm]['raw'] for v in visits]
                first.append(raw[0])
                changes.append(mean(abs(r-l) for l, r in combinations(raw, 2)))
            result = within['analysis']['models'][arm]
            self.assertAlmostEqual(result['reference_sd']['estimate'], stdev(first))
            self.assertAlmostEqual(result['relative']['estimate'], mean(changes) / stdev(first))
        self.assertNotIn('within', study.EXPOSURES)

    def test_lost_first_run_does_not_erase_later_pairs(self):
        rows, rules, groups = repeated('harmony', n=6)
        initial = groups['within'][0][0]
        del rows[initial]['scores']
        del rows[initial]['error']
        data = study.original.evaluate(rows, 'harmony', groups, 71)
        study.recount.technical(rows, data, 'harmony', rules, 71)
        within = data['conditions']['within']
        self.assertEqual((within['contributing'], within['pairs']), (3, 40))
        for arm in ('E', 'V'):
            v = within['analysis']['models'][arm]
            self.assertIsNone(v['relative']['estimate'])
            self.assertIsNone(v['reference_sd']['estimate'])
            self.assertIsNotNone(v['raw_drift']['estimate'])

    def test_evidence_must_match_the_frozen_baseline(self):
        data = example('motion')
        data[3]['scored'] -= 1
        with self.assertRaises(ValueError):
            study.comparison(*data, reps=71)
        data = example('harmony')
        row = next(r for r in data[0] if 'scores' in r)
        del row['scores']['AdaptiveE']
        with self.assertRaises(ValueError):
            study.comparison(*data, reps=71)

    def test_each_criterion_and_repeat_required(self):
        for flag in (False, True):
            answer = study.recommendation(recipe(flag), technical())
            self.assertIs(answer['new_experiment'], flag)
            self.assertFalse(answer['clinical_use'])
            self.assertFalse(answer['replace_application'])
        for group in study.RUNS:
            for name in recipe()[group]['criteria']:
                c = recipe()
                c[group]['criteria'][name] = False
                self.assertFalse(study.recommendation(c, technical())['new_experiment'])
            for exposure in study.EXPOSURES:
                mode = 'harmony' if exposure == 'across' else 'motion'
                for change in (.001, None):
                    s = technical()
                    s[mode][group]['results']['E']['conditions'][exposure]['analysis'] = (
                        None if change is None else dict(contrasts={'V-E':dict(relative=dict(estimate=change))}))
                    self.assertFalse(study.recommendation(recipe(), s)['new_experiment'])

    def test_missing_criterion_fails_closed(self):
        c = recipe()
        del c['first']['criteria']['coverage']
        with self.assertRaises(ValueError):
            study.recommendation(c, technical())
