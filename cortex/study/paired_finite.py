"""Finite, class-stratified bootstrap distribution for small paired studies.

An audit of the resampling calculation conditional on existing predictions.
It does not account for new training samples or between-center variation.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import lcm
from typing import Sequence


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sample_sums(values: Sequence[int]):
    """Frequency of every possible sum in n ordered draws with replacement."""
    require(0 < len(values) <= 64 and all(type(v) is int and abs(v) <= 3 for v in values),
            'Expected 1 to 64 small integer differences in one class')
    frequencies = Counter(values)
    current = Counter({0: 1})
    for _ in values:
        next_sums = Counter()
        for total, n in current.items():
            for value, multiplicity in frequencies.items():
                next_sums[total + value] += n * multiplicity
        current = next_sums
    require(sum(current.values()) == len(values) ** len(values), 'Incorrect draw count')
    return current


def exact_difference(controls, cases, views=1):
    """Equal class weights. One integer net difference per person across all views."""
    require(type(views) is int and views in (1, 3), 'Use one original or all three altered images')
    left, right = sample_sums(controls), sample_sums(cases)
    require(all(abs(v) <= views for group in (controls, cases) for v in group),
            'A classification difference cannot exceed the number of views')
    a, b = len(controls), len(cases)
    scale = lcm(a, b)
    unit = 2 * views * scale
    distribution = Counter()
    for x, xc in left.items():
        for y, yc in right.items():
            distribution[x * (scale // a) + y * (scale // b)] += xc * yc
    draws = a ** a * b ** b
    require(sum(distribution.values()) == draws, 'Joint draw count mismatch')
    numerator = sum(k * v for k, v in distribution.items())
    expected = Fraction(numerator, unit * draws)
    observed = (Fraction(sum(controls), a) + Fraction(sum(cases), b)) / (2 * views)
    require(expected == observed, 'Expected value differs from observed difference')

    def quantile(r):
        cumulative = 0
        for k, v in sorted(distribution.items()):
            cumulative += v
            if 40 * cumulative >= r * draws:
                return Fraction(k, unit)
        raise ArithmeticError('Unreachable distribution target')

    return dict(point=observed, low=quantile(1), high=quantile(39), support=len(distribution),
                draws=draws)
