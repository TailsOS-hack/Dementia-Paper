"""Artificial evidence only. No access to clinical scans or volunteers."""
from copy import deepcopy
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
                            # No unique reference scan for these unordered repeats.
                            self.assertIsNone(item['estimate'])
                            self.assertIsNone(item['ci'])
                            self.assertEqual(item['valid'], 0)
                        else:
                            self.assertEqual(item['estimate'], 0.)
                            self.assertTrue(item['constant'])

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
