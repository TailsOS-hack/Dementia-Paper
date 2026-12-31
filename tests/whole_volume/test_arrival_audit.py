"""Directly enumerate independent resolutions of all unknown references."""
from dataclasses import replace
from itertools import product
import json
import unittest

from cortex.study.arrival_audit import Referral, Review, Observation, evaluate
from cortex.study.arrival_example import fixture


def possibilities(labels):
    choices = {'?': (0, 1), 'Y': (1,), 'N': (0,)}
    return product(*(choices[x] for x in labels))


def interval(values):
    return dict(lower=min(values), upper=max(values)) if values else None


def exhaustive(rows):
    """Literal resolutions. The first series is chosen when an event is seen."""
    offered, unsuitable, counts = [], [], []
    for labels in product(*(possibilities(x) for x, _ in rows)):
        yes = [j for j, s in enumerate(labels) if any(s)]
        no = [j for j, s in enumerate(labels) if not any(s)]
        if yes:
            offered.append(sum(rows[j][1] == 1 and labels[j][0] for j in yes) / len(yes))
        if no:
            unsuitable.append(sum(rows[j][1] == 1 for j in no) / len(no))
        count = sum(seen == 1 and not choices[0] for choices, (_, seen) in zip(labels, rows))
        # The observation may have been lost. It could conceal a choice of
        # any series including one with a valid alternative in the export.
        uncertain = sum(seen == 2 and 0 in choices for choices, (_, seen) in zip(labels, rows))
        counts.extend((count, count + uncertain))
    return interval(offered), interval(unsuitable), [min(counts), max(counts)]


def actual(rows):
    a, b, c = [], [], []
    codes = {'Y': 'yes', 'N': 'no', '?': 'unknown'}
    for person, (symbols, seen) in enumerate(rows, start=1):
        a.append(Referral(person, 1, 'consecutive', len(symbols)))
        for i, symbol in enumerate(symbols, start=1):
            answer = codes[symbol]
            b.append(Review(person, i, answer, answer, answer if answer == 'unknown' else None))
        state = ('not_attempted', 'visible', 'unobserved')[seen]
        c.append(Observation(person, state, 1 if seen == 1 else None))
    block, = evaluate(a, b, c)
    events = block['events']
    assert events['anatomy'] == events['shown']
    event = events['shown']
    return (event['verified_suitable_event_given_suitable_export'],
            event['verified_event_given_unsuitable_export'],
            event['unsuitable_count_range_including_missing_observations'])


class Arrivals(unittest.TestCase):
    def test_exhaustive(self):
        examples = [(''.join(seq), seen)
                    for n in (1, 2) for seq in product('YN?', repeat=n) for seen in range(3)]
        tested = 0
        for pair in product(examples, repeat=2):
            self.assertEqual(actual(pair), exhaustive(pair), pair)
            tested += 1
        self.assertEqual(tested, 1296)

    def test_only_unknown(self):
        for data in [(('?', 1),), (('?', 0),), (('?', 2),), (('??', 1),),
                     (('YY', 1),), (('NN', 1),), (('Y?', 1), ('?N', 2), ('???', 1))]:
            self.assertEqual(actual(data), exhaustive(data))
        self.assertEqual(actual((('?', 1),))[0], dict(lower=1, upper=1))
        self.assertEqual(actual((('??', 1),))[0], dict(lower=0, upper=1))
        self.assertIsNone(actual((('NN', 1),))[0])
        self.assertIsNone(actual((('YY', 1),))[1])

    def test_accounting(self):
        a, b, c = fixture()
        report = evaluate(a, b, c)
        self.assertEqual(report, evaluate(reversed(a), reversed(b), reversed(c)))
        self.assertEqual(len(report), 3)
        challenge, primary, empty = report
        self.assertEqual(challenge['sample'], 'challenge')
        self.assertEqual([primary[k] for k in ('planned', 'arrived', 'series')], [12, 11, 18])
        self.assertEqual(primary['series_eligibility'], {'yes': 8, 'no': 7, 'unknown': 3})
        self.assertEqual(primary['adjudications'], 7)
        self.assertEqual(primary['multiple_known_suitable'], 2)
        self.assertEqual(primary['initial_pairs']['yes']['no'], 3)
        self.assertEqual(primary['initial_pairs']['no']['yes'], 1)
        self.assertEqual(sum(primary['states'].values()), 12)
        seen = primary['events']['shown']
        entry = primary['events']['anatomy']
        self.assertEqual([entry['verified_events'], seen['verified_events']], [6, 3])
        self.assertEqual(seen['unsuitable_with_known_alternative'], 1)
        self.assertEqual(entry['unsuitable_count_range_including_missing_observations'], [2, 5])
        self.assertEqual(seen['unsuitable_count_range_including_missing_observations'], [1, 3])
        self.assertEqual(seen['verified_suitable_event_given_suitable_export'],
                         dict(lower=1/7, upper=2/7))
        self.assertEqual(empty['planned'], 1)
        self.assertEqual(empty['arrived'], 0)
        self.assertIsNone(empty['events']['shown']['verified_event_given_unsuitable_export'])
        self.assertNotIn('person', json.dumps(report, allow_nan=False))

    def test_fail_on_bad_linkage(self):
        a, b, c = fixture()
        for data in [([], [], []), (a[1:], b, c), (a, b[1:], c), (a, b, c[1:]),
                     (a + [replace(a[0], institution=4)], b, c),
                     (a + [replace(a[1], sample='challenge')], b, c),
                     (a, b + [b[0]], c), (a, b, c + [c[0]]),
                     (a, b + [replace(b[0], person=999)], c),
                     (a, b, c + [replace(c[0], person=111)])]:
            with self.assertRaises(ValueError):
                evaluate(*data)

    def test_fail_on_invalid_codes(self):
        a, b, c = fixture()
        for kw in [dict(person=True), dict(series=-1), dict(series=0.0),
                   dict(institution=0), dict(sample='pooled')]:
            with self.assertRaises(ValueError):
                evaluate([replace(a[0], **kw)] + a[1:], b, c)
        for kw in [dict(ordinal=True), dict(ordinal=2), dict(person=False),
                   dict(first='unknown'), dict(second='no'), dict(third='no')]:
            with self.assertRaises(ValueError):
                evaluate(a, [replace(b[0], **kw)] + b[1:], c)
        for kw in [dict(first='label'), dict(third='maybe'), dict(third=None)]:
            with self.assertRaises(ValueError):
                evaluate(a, [b[0], replace(b[1], **kw)] + b[2:], c)

    def test_incompatible_observation(self):
        a, b, c = fixture()
        for idx, kw in [(0, dict(state='reader_stop')), (1, dict(state='no_export')),
                        (1, dict(selected=1)), (2, dict(state='inspection_only')),
                        (3, dict(selected=1)), (4, dict(selected=None)), (4, dict(selected=0)),
                        (4, dict(selected=3)), (4, dict(selected=True)), (4, dict(selected=1.0)),
                        (5, dict(selected=None)), (6, dict(state='unobserved')),
                        (7, dict(state='example')), (8, dict(person=1.0))]:
            copy = list(c)
            copy[idx] = replace(copy[idx], **kw)
            with self.assertRaises(ValueError):
                evaluate(a, b, copy)


if __name__ == '__main__':
    unittest.main()
