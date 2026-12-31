"""WHV-L15. Flag frequencies and within-center orderings. FTD has no binary target."""
from __future__ import annotations

from collections import Counter
from math import fsum, lcm, isfinite

import numpy as np
from scipy.stats import binom

from cortex.study.prepare import require


SEED = 150031
REPEATS = 10_000
CENTERS = ('COB', 'CLB')
OTHER = ('AD', 'CN')


def checked(row, cutoff):
    p = row['p']
    require(row['group'] in ('FTD', *OTHER) and row['center'] in CENTERS and
            row['sex'] in ('M', 'F', None) and
            (row['age'] is None or 18 <= row['age'] <= 110), 'Unresolved membership')
    require(type(row['accepted']) is bool and row['accepted'] is (p is not None) and
            ((p is None and row['call'] is None) or
             (type(p) is float and isfinite(p) and 0 <= p <= 1 and row['call'] is (p >= cutoff))),
            'Invalid score or unstated decision rule')


def counts(cases):
    n = len(cases)
    require(n > 0, 'Empty planned stratum')
    flags = sum(a['call'] is True for a in cases)
    low = sum(a['call'] is False for a in cases)
    m = flags + low
    return dict(planned=n, flagged=flags, below=low, missing=n-m, available=m, all=flags/n,
                scored=flags/m if m else None, unavailable=(n-m)/n,
                bounds=[flags/n, (flags+n-m)/n])


def ordering(left, right, matched):
    """Each available pair is counted once. The repeated people are not independent."""
    def decompose(rows):
        return (np.asarray([a[k] if a[k] is not None else np.nan for a in rows], dtype='d')
                for k in ('p', 'age'))
    x, age1 = decompose(left)
    y, age2 = decompose(right)
    use = np.isfinite(x[:, None]) & np.isfinite(y[None, :])
    if matched:
        a = np.asarray([r['sex'] or '' for r in left], dtype='U1')
        b = np.asarray([r['sex'] or '' for r in right], dtype='U1')
        use &= (a[:, None] != '') & (a[:, None] == b[None, :])
        use &= np.abs(age1[:, None] - age2[None, :]) <= 3
    ties = int(np.count_nonzero(use & (x[:, None] == y[None, :])))
    wins = int(np.count_nonzero(use & (x[:, None] > y[None, :])))
    n = int(use.sum())
    return dict(pairs=n, higher=wins, ties=ties, fraction=(wins+.5*ties)/n if n else None,
                left=int(use.any(axis=1).sum()), right=int(use.any(axis=0).sum()))


def intervals(cells):
    require(len(cells) == 2 and all(len(cell) for cell in cells), 'Require two groups')
    generator = np.random.Generator(np.random.PCG64(SEED))
    simulations = np.zeros(REPEATS, dtype=np.int64)
    scale = lcm(*(len(cell) for cell in cells))
    masses = []
    for cell in cells:
        n = len(cell)
        values = np.asarray([r['call'] is True for r in cell], dtype=np.int64)
        picks = generator.integers(n, size=(REPEATS, n))
        simulations += values[picks].sum(axis=1) * (scale//n)
        weights = np.zeros(scale+1, dtype='d')
        weights[::scale//n] = binom.pmf(np.arange(n+1), n, values.mean())
        masses.append(weights)
    mass = np.convolve(*masses)
    grid = np.arange(2*scale+1)/(2*scale)
    mean = sum(sum(r['call'] is True for r in cell)/len(cell) for cell in cells)/2
    require(np.all(mass >= 0) and abs(mass.sum()-1) < 1e-12 and
            abs(fsum(grid * mass)-mean) < 1e-12, 'Invalid probability distribution')
    cdf = mass.cumsum()
    simulated = np.bincount(simulations, minlength=len(grid)).cumsum()/REPEATS
    q = [.025, .975]
    return dict(estimate=mean, seed=SEED, repeats=REPEATS, denominator=2*scale,
                bootstrap=np.quantile(simulations/(2*scale), q, method='linear').tolist(),
                exact=grid[np.searchsorted(cdf, q)].tolist(),
                max_cdf_gap=float(np.max(np.abs(cdf-simulated))))


def summarize(rows, cutoff, expected):
    require(isfinite(cutoff) and 0 <= cutoff <= 1, 'Invalid cutoff')
    for row in rows:
        checked(row, cutoff)
    require(Counter((r['center'], r['group']) for r in rows) == expected and
            len({r['key'] for r in rows}) == len(rows), 'Missing or repeated record')
    cells, results = [], {}
    for c in CENTERS:
        blocks = {g: [r for r in rows if r['center'] == c and r['group'] == g]
                  for g in ('FTD', *OTHER)}
        cell = sorted(blocks['FTD'], key=lambda r: r['key'])
        cells.append(cell)
        results[c] = dict(groups={k: counts(v) for k, v in blocks.items()},
                          ordering={g: {name: ordering(blocks[g], cell, flag)
                                        for name, flag in (('all', False), ('matched', True))}
                                    for g in OTHER})
    rows_by_center = [results[c]['groups']['FTD'] for c in CENTERS]
    equal = {}
    for k in ('all', 'scored', 'unavailable'):
        values = [v[k] for v in rows_by_center]
        equal[k] = None if None in values else sum(values)/2
    equal['bounds'] = [sum(v['bounds'][j] for v in rows_by_center)/2 for j in range(2)]
    distribution = intervals(cells)
    require(abs(distribution['estimate']-equal['all']) < 1e-12, 'Weighting error')
    return dict(centers=results, pooled=counts(cells[0]+cells[1]), equal=equal,
                distribution=distribution)
