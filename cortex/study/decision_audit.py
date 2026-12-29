"""WHV-P2, I1 and G1. Verify signs of paired class differences exactly.

This companion preserves all original estimates, threshold choices and
research decisions. Run after the clinical reports. No individual outputs.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
import numpy as np
from cortex.study import clinical_check as check

LEVELS = check.LEVELS


def endpoints(values, denominator):
    """Linear percentiles at 1/40 and 39/40 with no float conversion."""
    x = sorted(values)
    check.verify(len(x) > 1 and denominator > 0)

    def value(q):
        a, rest = divmod((len(x)-1)*q, 40)
        return Fraction((40-rest)*int(x[a]) + rest*int(x[a+1]), 40*denominator)

    return value(1), value(39)


def exact(labels, difference, multiplicities):
    """Differences in numbers of correct calls per participant, one or three views."""
    y, d, w = [np.asarray(v) for v in (labels, difference, multiplicities)]
    check.verify(y.ndim == 1 and y.dtype.kind in 'biu' and 2 <= len(y) <= 1000 and
                 set(y) == {0, 1} and d.ndim == 2 and d.dtype.kind == 'i' and
                 len(d) == len(y) and d.shape[1] in (1, 3) and
                 (d >= -1).all() and (d <= 1).all() and
                 w.ndim == 2 and w.shape[1] == len(y) and w.shape[0] > 1 and
                 w.dtype.kind in 'iu' and (w >= 0).all() and (w <= len(y)).all())
    controls, cases = [y == k for k in [0, 1]]
    n0, n1 = int(controls.sum()), int(cases.sum())
    w = w.astype(np.int64)
    for subgroup in [controls, cases]:
        check.verify(np.all(w[:, subgroup].sum(1) == subgroup.sum()))
    # Use the same denominator for the point and every stratified resample.
    denominator = 2*n0*n1*d.shape[1]
    votes = d.sum(1, dtype=np.int64) * np.where(controls, n1, n0)
    point = Fraction(int(votes.sum()), denominator)
    bounds = endpoints(w @ votes, denominator)
    return point, bounds


def changes(rows, labels, arm):
    records, cuts = rows['people'], rows['thresholds'][arm]
    check.verify(len(records) == len(labels) == len(cuts))
    calls = np.zeros((len(records), 4), dtype=int)
    for i, (row, label, cutoff) in enumerate(zip(records, labels, cuts, strict=True)):
        for j, level in enumerate(LEVELS):
            entry = row[level]
            score = entry.get(arm)
            check.verify((score is None) == ('failure' in entry))
            if score is not None:
                check.verify(0 <= score <= 1 and 0 <= cutoff <= 1)
                calls[i, j] = int((score >= cutoff) == label)
    return calls


def class_rate(row):
    """A failed input cannot contribute a correct call."""
    return (Fraction(row['tp'], row['ad']) + Fraction(row['tn'], row['cn']))/2


def compare(rows, labels, report):
    pairs = report['differences'] if 'differences' in report else {'F_E': report['difference']}
    decisions = {k:changes(rows, labels, k) for k in report['arms']}
    weights = check.bootstrap(labels)
    verified = {}
    for key, contrasts in pairs.items():
        a, b = key.split('_')
        diff = decisions[a]-decisions[b]
        for field, where in [('clean_balanced', slice(0, 1)), ('stressed_balanced', slice(1, 4))]:
            levels = LEVELS[where]
            first, second = [report['arms'][k]['views'] for k in [a, b]]
            by_table = sum(class_rate(first[j])-class_rate(second[j]) for j in levels)/len(levels)
            point, interval = exact(labels, diff[:, where], weights)
            check.verify(point == by_table)
            prior = contrasts[field]
            check.equal((float(point), list(map(float, interval))), (prior['mean'], prior['ci']))
            mismatch = tuple(k for k, q, r in zip(
                ('point', 'lower', 'upper'), (point, *interval), (prior['mean'], *prior['ci']), strict=True
            ) if (q < 0) != (r < 0) or (q > 0) != (r > 0))
            verified[key, field] = point, interval, mismatch
    return verified


def audit(root, key):
    check.check(root, key)
    folder = root/key/'results'
    report = check.load(folder/('summary.json' if key == 'p2' else 'clinical.json'))['summary']
    records = check.load(folder/('records.json' if key == 'p2' else 'clinical-records.json'))
    roster = check.load(root/'tensors/index.json')['participants']
    results = {}
    for stage, group in [('train', 'internal'), ('val', 'historical_validation')]:
        labels = [r['y'] for r in roster if r['split'] == stage]
        results[stage] = compare(records[stage], labels, report[group])
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    for study in ('p2', 'i1', 'g1'):
        for part, data in audit(args.root, study).items():
            for (contrast, statistic), (estimate, bounds, drift) in data.items():
                print(study, part, contrast, statistic, estimate, *bounds,
                      'sign differences', ','.join(drift) or 'none')
