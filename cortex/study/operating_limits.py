"""WHV-L4. Finite-sample bounds on performance attainable by thresholding.

This module returns no fitted decision rule. Scores never leave the analysis.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import comb, ceil

import numpy as np

from cortex.study import statistics
from cortex.study.prepare import require

TARGET = Fraction(17, 20)


@lru_cache(maxsize=128)
def precise_count(n):
    """Smallest numerator meeting the point and lower-bound requirements."""
    require(type(n) is int and 1 <= n <= 1000, 'Invalid class size')
    target = ceil(TARGET*n)
    total = 0
    need = n+1
    for k in range(n, target-1, -1):
        total += comb(n, k)*4**k
        if 40*total > 5**n:
            break
        need = k
    # At the boundary check both sides against the study implementation.
    if need <= n:
        require(statistics.exact(need, n)[0] >= .8, 'Required count is too low')
    if need > target:
        require(statistics.exact(need-1, n)[0] < .8, 'Required count is too high')
    return need


def sample(y, scores):
    """Class sizes retain every unscored record. Indices 0 and 1 mean CN and AD."""
    y = np.asarray(y)
    z = np.asarray(scores)
    require(y.ndim == 1 and y.shape == z.shape and 2 <= len(y) <= 1000
            and y.dtype.kind in 'iuf' and z.dtype.kind in 'iuf'
            and set(y) == {0, 1} and not np.isinf(z).any(), 'Invalid development table')
    # Reject lossy integer or extended floating conversions that can create ties.
    require(z.dtype.itemsize <= 8 and (z.dtype.kind == 'f' or
            all(abs(int(q)) <= 2**53 for q in z)), 'Score precision loss')
    return tuple((int((y == k).sum()),
                  tuple(sorted(z[(y == k) & np.isfinite(z)].astype(float).tolist(),
                               reverse=bool(k)))) for k in (0, 1))


def quality(cohort, rate, precise=False):
    """Use order statistics without choosing an operating point."""
    if rate == 0 and not precise:
        return 'attainable'
    require(0 < rate <= 1 and (not precise or rate == TARGET), 'Wrong target')
    counts = [[precise_count(n) if precise else ceil(n*rate) for n, _ in item]
              for item in cohort]
    if any(k > n for item, req in zip(cohort, counts, strict=True)
           for (n, _), k in zip(item, req, strict=True)):
        return 'sample_size'
    if any(k > len(s) for item, req in zip(cohort, counts, strict=True)
           for (_, s), k in zip(item, req, strict=True)):
        return 'coverage'
    ends = [[s[k-1] for (_, s), k in zip(item, req, strict=True)]
            for item, req in zip(cohort, counts, strict=True)]
    if any(a >= b for a, b in ends):
        return 'ordering'
    if max(a for a, _ in ends) >= min(b for _, b in ends):
        return 'shared_scale'
    return 'attainable'


def optimum(cohort):
    """Find the greatest common attainable class rate as an exact fraction."""
    scores = sorted({Fraction(j, n) for item in cohort for n, s in item
                     for j in range(len(s)+1)})
    left, right = 0, len(scores)
    while left+1 < right:
        mid = (left+right)//2
        if quality(cohort, scores[mid]) == 'attainable':
            left = mid
        else:
            right = mid
    return scores[left]


def operating(cohort, t):
    # Number of correct CN and AD at one cutoff, in the original groups.
    return tuple((sum(x < t for x in neg), sum(x >= t for x in pos))
                 for (_, neg), (_, pos) in cohort)


def direct(cohort):
    """Independent count scan, including both constant calls and all tied blocks."""
    people = [n for item in cohort for n, _ in item]
    sizes = [len(s) for item in cohort for _, s in item]
    exact = [precise_count(n) for n in people]
    cutoffs = sorted({x for item in cohort for _, s in item for x in s})
    best = Fraction(0)
    point = precise = False
    for value in [*cutoffs, float('inf')]:
        counts = [a for pair in operating(cohort, value) for a in pair]
        minimum = min(Fraction(a, n) for a, n in zip(counts, people, strict=True))
        best = max(best, minimum)
        point |= all(20*k >= 17*n for k, n in zip(counts, people, strict=True))
        precise |= all(k >= j for k, j in zip(counts, exact, strict=True))
    cap = min(Fraction(k, n) for k, n in zip(sizes, people, strict=True))
    return best, cap, point, precise


def analyze(tables, fixed=None):
    """One scale at one or two development centers, no individual outputs."""
    require(isinstance(tables, (list, tuple)) and 1 <= len(tables) <= 2,
            'One or two development centers required')
    require(fixed is None or (type(fixed) in (float, int) and np.isfinite(fixed)),
            'Invalid locked operating point')
    cohort = [sample(y, z) for y, z in tables]
    best = optimum(cohort)
    point = quality(cohort, TARGET)
    precise = quality(cohort, TARGET, True)
    brute, cap, first, second = direct(cohort)
    require(best == brute and 0 <= best <= cap <= 1 and
            first == (point == 'attainable') == (best >= TARGET) and
            second == (precise == 'attainable') and (not second or first),
            'Rank and enumeration calculations disagree')
    per_center = min(optimum([item]) for item in cohort)
    require(best <= per_center <= cap and (point == 'shared_scale') ==
            (per_center >= TARGET > best), 'Inconsistent common cutoff restriction')
    locked = remaining = None
    if fixed is not None:
        ok = operating(cohort, fixed)
        locked = min(Fraction(a, n)
                     for item, hits in zip(cohort, ok, strict=True)
                     for (n, _), a in zip(item, hits, strict=True))
        remaining = best-locked
        require(remaining >= 0 and 1-locked == (1-cap)+(cap-per_center)+
                (per_center-best)+remaining, 'Inconsistent fixed-point decomposition')
    return dict(centers=len(cohort), target=point, target_with_lower_bound=precise,
                coverage_limit=float(cap), separate_limit=float(per_center),
                common_limit=float(best), locked=float(locked) if locked is not None else None,
                missing_loss=float(1-cap), ranking_loss=float(cap-per_center),
                shared_loss=float(per_center-best),
                operating_loss=float(remaining) if remaining is not None else None)


def coarsening(tables):
    """Check all scores sharing the same raw scale, including between-center pairs."""
    x, y = [], []
    for raw, calibrated in tables:
        a, b = np.asarray(raw, 'd'), np.asarray(calibrated, 'd')
        require(a.shape == b.shape and a.ndim == 1 and not np.isinf(a).any()
                and not np.isinf(b).any() and np.isfinite(a[np.isfinite(b)]).all()
                and ((0 <= b[np.isfinite(b)]) & (b[np.isfinite(b)] <= 1)).all(),
                'Invalid score mapping')
        x.extend(a[np.isfinite(b)].tolist())
        y.extend(b[np.isfinite(b)].tolist())
    flat = reverse = split = 0
    for i, (a, b) in enumerate(zip(x, y, strict=True)):
        for c, d in zip(x[:i], y[:i], strict=True):
            flat += int(a != c and b == d)
            reverse += int(a != c and b != d and (a < c) != (b < d))
            split += int(a == c and b != d)
    return dict(common=len(x), pairs=comb(len(x), 2), collapsed=flat, reversed=reverse,
                split_ties=split)
