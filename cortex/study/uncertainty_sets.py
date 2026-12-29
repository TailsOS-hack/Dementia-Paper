"""WHV-L6. Class-conditional inclusion sets and finite rank diagnostics.

No image, identity or fitted estimator enters this module. Each application
receives calibration scores by class and an unlabeled vector to assess.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import comb, isfinite

from cortex.study.prepare import require
from cortex.study.statistics import exact


ALLOWANCES = (10, 5, 20)  # percentages
KINDS = ('V', 'E', 'B', 'A', 'J')
LABELS = ('CN', 'AD')
LIMIT = 1000
NONE, CN, AD, BOTH = 0, 1, 2, 3  # bit sets. Python None denotes technical failure.


def count(x):
    return type(x) is int and 0 <= x <= LIMIT


def finite(x):
    return (type(x) is float and isfinite(x)) or (type(x) is int and abs(x) <= 2**53)


def label(x):
    return type(x) is int and x in (0, 1)


def position(n, pct):
    require(count(n) and n > 0 and type(pct) is int and pct in ALLOWANCES,
            'Invalid sample size or allowance')
    return pct*(n+1)//100


def upper(n, m, k, h):
    """Tie-free upper tail of omitted labels by two independent subset counts."""
    require(all(count(v) for v in (n, m, k, h)) and n > 0 and m > 0 and k <= n and h <= m,
            'Invalid rank problem')
    return _upper(n, m, k, h)


@lru_cache(maxsize=4096)
def _upper(n, m, k, h):
    if k == 0:
        return Fraction(int(h == 0))
    # Uniform locations of calibration examples among sorted class margins.
    prefix = k + h - 1
    ways = comb(n+m, n)
    favorable = sum(comb(prefix, j)*comb(n+m-prefix, n-j) for j in range(k))
    # Or count outcomes placing the kth calibration entry after exactly d
    # new examples. Adjacent d values are disjoint, including both endpoints.
    masses = [comb(k+d-1, k-1)*comb(n+m-k-d, n-k) for d in range(m+1)]
    require(sum(masses) == ways and sum(masses[h:]) == favorable,
            'Rank distribution failed normalization')
    require((n+1)*sum(i*v for i, v in enumerate(masses)) == m*k*ways,
            'Unexpected reference mean')
    return Fraction(favorable, ways)


def prediction_sets(calibration, scores, pct):
    """Assign both candidate labels before receiving any assessment labels."""
    require(type(calibration) in (tuple, list) and len(calibration) == 2 and
            type(scores) in (tuple, list) and count(len(scores)) and scores,
            'Invalid calibration or assessment sample')
    margins = []
    for y, values in enumerate(calibration):
        require(type(values) in (tuple, list) and count(len(values)) and
                len(values) >= 5 and all(finite(v) for v in values),
                'Invalid class calibration sample')
        margins.append(sorted(v if y else -v for v in values))
    ranks = tuple(position(len(row), pct) for row in margins)
    answer = []
    for value in scores:
        if value is None:
            answer.append(None)
            continue
        require(finite(value), 'Nonfinite or invalid assessment score')
        membership = 0
        for y, (ordered, k) in enumerate(zip(margins, ranks, strict=True)):
            x = value if y else -value
            # r includes all ties. The p value must strictly exceed the allowance.
            r = bisect_right(ordered, x)
            keep = 100*(r+1) > pct*(len(ordered)+1)
            require(keep == (k == 0 or x >= ordered[k-1]), 'Inconsistent rank test')
            if keep:
                membership |= 1 << y
        answer.append(membership)
    return tuple(answer)


@lru_cache(maxsize=8192)
def _interval(a, b):
    return tuple(exact(a, b)) if b else None


def proportion(a, b):
    require(count(a) and count(b) and a <= b, 'Invalid proportion')
    ci = _interval(a, b)
    return dict(numerator=a, denominator=b, rate=a/b if b else None,
                ci=list(ci) if ci is not None else None)


def check_answers(values):
    require(type(values) in (list, tuple) and 0 < len(values) <= LIMIT and
            all(v is None or type(v) is int and v in (NONE, CN, AD, BOTH) for v in values),
            'Invalid prediction sets')


def class_summary(values, y, calibration_total, n, pct, focal=False):
    """One reference class. Failures cannot be turned into empty sets."""
    check_answers(values)
    require(label(y) and count(n) and count(calibration_total) and
            5 <= n <= calibration_total and type(focal) is bool,
            'Invalid class or calibration counts')
    k = position(n, pct)
    counts = Counter(values)
    total = len(values)
    m = total-counts[None]
    c, w = counts[1 << y], counts[1 << (1-y)]
    b, z = counts[BOTH], counts[NONE]
    require(m >= 5 and c+w+b+z == m and (k > 0 or w+z == 0),
            'Missing class or impossible omission')
    out = dict(total=total, scored=m, failures=total-m, correct=c, wrong=w, both=b,
               empty=z, calibration_total=calibration_total, calibration_scored=n,
               k=k, forced=k == 0, expected_inclusion=1-k/(n+1),
               availability=proportion(m, total), inclusion=proportion(c+b, m),
               singleton=proportion(c+w, total), correct_singleton=proportion(c, total),
               wrong_singleton=proportion(w, total), unresolved=proportion(total-c-w, total),
               conditional_error=proportion(w, c+w))
    if focal:
        require(pct == 10, 'Tail diagnostics restricted to the prespecified setting')
        q = upper(n, m, k, w+z)
        out['reference_tail'] = dict(probability=float(q), numerator=q.numerator,
                                     denominator=q.denominator)
    return out


def agreement(first, second, y):
    """Each row must have the very same person in both orderings."""
    check_answers(first)
    check_answers(second)
    require(label(y) and len(first) == len(second), 'Invalid comparison')
    categories = Counter()
    for a, b in zip(first, second, strict=True):
        require((a is None) == (b is None), 'Technical coverage changed between orders')
        if a is None:
            categories['failed'] += 1
        elif a in (NONE, BOTH) and b in (NONE, BOTH):
            categories['both_unresolved'] += 1
        elif a in (NONE, BOTH) or b in (NONE, BOTH):
            categories['one_unresolved'] += 1
        elif a != b:
            categories['opposed'] += 1
        elif a == (1 << y):
            categories['same_correct'] += 1
        else:
            categories['same_wrong'] += 1
    keys = ('same_correct', 'same_wrong', 'opposed', 'one_unresolved',
            'both_unresolved', 'failed')
    require(sum(categories[x] for x in keys) == len(first), 'Incomplete paired counts')
    return dict(total=len(first), **{k: proportion(categories[k], len(first)) for k in keys})


def aggregate(rows, focal):
    """Equal weight across the six orders and two classes, without pooling."""
    require(type(focal) is bool and len(rows) == 12, 'Incomplete order comparison')
    result = {}
    for name in ('availability', 'inclusion', 'singleton', 'correct_singleton',
                 'wrong_singleton', 'unresolved', 'conditional_error'):
        values = [Fraction(v[name]['numerator'], v[name]['denominator']) for v in rows
                  if v[name]['denominator']]
        result[name] = dict(defined=len(values),
                            minimum=float(min(values)) if values else None,
                            maximum=float(max(values)) if values else None,
                            mean=float(sum(values)/12) if len(values) == 12 else None)
    result['forced'] = sum(v['forced'] for v in rows)
    require(all(('reference_tail' in v) == focal for v in rows), 'Misplaced tail')
    if focal:
        tails = [Fraction(v['reference_tail']['numerator'], v['reference_tail']['denominator'])
                 for v in rows]
        result.update(smallest_tail=float(min(tails)),
                      twelve_row_bound=float(min(1, 12*min(tails))))
    return result
