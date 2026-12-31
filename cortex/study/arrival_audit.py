"""Technical first-attempt accounting. No file reader, imaging or disease labels.

Manifests, two blinded ratings per series and a separate observer log are
linked in memory. Aggregate tables can still be sensitive. Never publish
real tables directly. See docs/whole-volume/arrival-study.md.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import product


SAMPLES = ('consecutive', 'challenge')
RATINGS = ('yes', 'no', 'unknown')
STATES = ('no_export', 'not_attempted', 'unobserved', 'choice_open',
          'reader_stop', 'inspection_only', 'after_entry_stop', 'visible')
EVENTS = {
    'anatomy': frozenset(('after_entry_stop', 'visible')),
    'shown': frozenset(('visible',)),
}


@dataclass(frozen=True)
class Referral:
    person: int
    institution: int
    sample: str
    series: int


@dataclass(frozen=True)
class Review:
    person: int
    ordinal: int
    first: str
    second: str
    third: str | None = None


@dataclass(frozen=True)
class Observation:
    person: int
    state: str
    # Inventory ordinals are one-based, never DICOM instance numbers.
    selected: int | None = None


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value, least=1):
    return type(value) is int and value >= least


def _adjudicate(r):
    _require(r.first in RATINGS and r.second in RATINGS, 'Missing first or second rating')
    if r.first == r.second and r.first != 'unknown':
        _require(r.third is None, 'Do not override a definitive agreement')
        return r.first
    _require(r.third in RATINGS, 'Adjudication required, including unresolved cases')
    return r.third


def _link(referrals, ratings, observations):
    census = {}
    for item in referrals:
        _require(type(item) is Referral and _integer(item.person)
                 and _integer(item.institution) and item.sample in SAMPLES
                 and _integer(item.series, 0), 'Invalid manifest')
        _require(item.person not in census, 'Repeat across people, hospitals or samples')
        census[item.person] = item
    _require(census, 'Empty manifest')
    by_series = defaultdict(dict)
    for r in ratings:
        _require(type(r) is Review and _integer(r.person) and r.person in census
                 and _integer(r.ordinal) and r.ordinal <= census[r.person].series,
                 'Unmatched series review')
        _require(r.ordinal not in by_series[r.person], 'Repeated series review')
        by_series[r.person][r.ordinal] = (r, _adjudicate(r))
    seen = {}
    for obs in observations:
        _require(type(obs) is Observation and _integer(obs.person)
                 and obs.person in census and obs.state in STATES, 'Invalid observation')
        _require(obs.person not in seen, 'Multiple first attempts')
        n = census[obs.person].series
        _require((n == 0) == (obs.state == 'no_export'), 'Export mismatch')
        if obs.selected is not None:
            _require(_integer(obs.selected) and obs.selected <= n, 'Series outside inventory')
            _require(obs.state in ('reader_stop', 'inspection_only', 'after_entry_stop', 'visible'),
                     'Selected series incompatible with observation')
        else:
            _require(obs.state not in ('inspection_only', 'after_entry_stop', 'visible'),
                     'Observed event missing selected series')
        seen[obs.person] = obs
    _require(seen.keys() == census.keys(), 'Record an outcome for every planned person')
    groups = defaultdict(list)
    for person, item in census.items():
        table = by_series[person]
        _require(len(table) == item.series, 'Review every series in the original inventory')
        pairs = [table[j] for j in range(1, item.series + 1)]
        groups[item.institution, item.sample].append((pairs, seen[person]))
    return groups


def _possible(rating):
    return (False, True) if rating == 'unknown' else (rating == 'yes',)


def _any(ratings):
    if 'yes' in ratings:
        return 'yes'
    return 'unknown' if 'unknown' in ratings else 'no'


def _states(ratings, ordinal):
    """All (eligible export, eligible verified event) pairs in constant space.

    Omitted or unresolved operator choices receive no credit. When the event
    happened, vary its series and the union of other candidates separately.
    """
    if ordinal is None:
        return {(available, False) for available in _possible(_any(ratings))}
    pos = ordinal - 1
    selected = _possible(ratings[pos])
    has_yes = any(x == 'yes' for j, x in enumerate(ratings) if j != pos)
    has_unknown = any(x == 'unknown' for j, x in enumerate(ratings) if j != pos)
    others = _possible('yes' if has_yes else 'unknown' if has_unknown else 'no')
    return {(choice or other, choice) for choice, other in product(selected, others)}


def _ratio(sets):
    """Exact limits conditional on a nonempty denominator. None is outside."""
    must_one = must_zero = can_one = can_zero = 0
    for states in sets:
        must_one += states == {True}
        must_zero += states == {False}
        can_one += True in states
        can_zero += False in states
    if not (can_one or can_zero):
        return None
    lo = Fraction(must_one, must_one + can_zero) if can_zero else Fraction(1)
    hi = Fraction(can_one, can_one + must_zero) if can_one else Fraction(0)
    return {'lower': float(lo), 'upper': float(hi)}


def _event(rows, accepted):
    n = wrong = unresolved = valid = alternative = hidden = 0
    eligible, ineligible = [], []
    for series, obs in rows:
        observed = obs.state in accepted
        ordinal = obs.selected if observed else None
        states = _states(series, ordinal)
        eligible.append({success if offered else None for offered, success in states})
        ineligible.append({None if offered else observed for offered, _ in states})
        if obs.state == 'unobserved' and any(r != 'yes' for r in series):
            hidden += 1
        if not observed:
            continue
        n += 1
        choice = series[ordinal - 1]
        valid += choice == 'yes'
        wrong += choice == 'no'
        alternative += choice == 'no' and 'yes' in series
        unresolved += choice == 'unknown'
    return {
        'verified_events': n, 'suitable': valid, 'unsuitable': wrong,
        'unsuitable_with_known_alternative': alternative,
        'unknown_selected_reference': unresolved,
        'possibly_unsuitable_in_missing_observations': hidden,
        'unsuitable_count_range_including_missing_observations':
            [wrong, wrong + unresolved + hidden],
        'verified_suitable_event_given_suitable_export': _ratio(eligible),
        'verified_event_given_unsuitable_export': _ratio(ineligible),
    }


def _summarize(rows):
    attempts = Counter(o.state for _, o in rows)
    pairs = Counter((r.first, r.second) for batch, _ in rows for r, _ in batch)
    adjudications = sum(r.third is not None for batch, _ in rows for r, _ in batch)
    arrivals = [([v for _, v in batch], obs) for batch, obs in rows if batch]
    series = Counter(x for options, _ in arrivals for x in options)
    presence = Counter(_any(options) for options, _ in arrivals)
    return {
        'planned': len(rows), 'arrived': len(arrivals), 'series': sum(series.values()),
        'states': {v: attempts[v] for v in STATES},
        'initial_pairs': {a: {b: pairs[a, b] for b in RATINGS} for a in RATINGS},
        'adjudications': adjudications,
        'series_eligibility': {v: series[v] for v in RATINGS},
        'exports_with_suitable_series': {v: presence[v] for v in RATINGS},
        'multiple_known_suitable': sum(ss.count('yes') >= 2 for ss, _ in arrivals),
        'events': {name: _event(arrivals, outcomes) for name, outcomes in EVENTS.items()},
    }


def evaluate(referrals, ratings, observations):
    """Private in-memory summaries for each institution and sampling frame.

    The caller supplies one stable positive integer per person. Institutional
    linkage, authorization and disclosure review remain outside this function.
    No participants, diagnoses, signed scores or files enter the result.
    """
    index = _link(referrals, ratings, observations)
    return [dict(institution=site, sample=sample, **_summarize(index[site, sample]))
            for site, sample in sorted(index)]
