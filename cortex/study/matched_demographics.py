"""WHV-L10. Extremes over equally close, disjoint AD and control pairs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from cortex.study.prepare import require

ARMS = ('A', 'B', 'E', 'V', 'R', 'J', 'Q', 'T', 'P1')
COMPARISONS = ('B-A', 'E-B', 'V-E', 'V-R', 'V-J', 'V-Q', 'V-T', 'V-P1')
POOLS = (('COB', False), ('CLB', False), ('CLB', True))
LIMIT = 10


def optimum(gaps, points, sign):
    """Missing edges have gap -1. Return size, total gap and doubled points."""
    a, b = gaps.shape
    m = min(a, b)
    require(points.shape == gaps.shape and sign in (-1, 1) and max(a, b) <= 281
            and gaps.dtype.kind == 'i' and points.dtype.kind == 'i'
            and np.all((gaps >= -1) & (gaps <= 3))
            and np.all((points >= -2) & (points <= 2)), 'Invalid matching matrix')
    if not m:
        return 0, 0, 0
    # Total change in signed points <= 4m. Total age gap <= 3m.
    weight = 4*m + 1
    bonus = 3*m*weight + 4*m + 1
    # A separate zero-cost dummy for every AD row allows unmatched people.
    cost = np.zeros((a, b+a), np.int64)
    cost[:, :b] = np.where(gaps < 0, 1,
                           gaps.astype(np.int64)*weight - bonus + sign*points.astype(np.int64))
    r, c = linear_sum_assignment(cost)
    cost_total = int(cost[r, c].sum())
    r, c = r[c < b], c[c < b]
    age = int(gaps[r, c].sum())
    value = int(points[r, c].sum())
    require(len(set(r)) == len(set(c)) == len(c) and np.all(gaps[r, c] >= 0)
            and cost_total == weight*age - bonus*len(c) + sign*value, 'Invalid assignment')
    return len(c), age, value


def validate(rows, scores):
    require(0 < len(rows) <= 281 and len({r['center'] for r in rows}) == 1
            and rows[0]['center'] in ('COB','CLB'), 'Mixed or ineligible center')
    for r in rows:
        require(type(r['y']) is int and r['y'] in (0, 1) and r['sex'] in ('F', 'M')
                and type(r['age']) in (int,float) and 0 <= r['age'] <= 125
                and float(r['age']).is_integer() and type(r['ok']) is bool
                and all(type(r[k]) is str for k in ('vendor','field')),
                'Unexpected grouping data')
    ok = np.array([r['ok'] for r in rows])
    require(set(scores) == set(ARMS), 'Unexpected method panel')
    for z in scores.values():
        require(z.shape == ok.shape and z.dtype.kind == 'f' and not np.isinf(z).any()
                and np.array_equal(np.isfinite(z), ok), 'Unverified score availability')


def design(rows, scores, scanner, usable):
    validate(rows, scores)
    require(not scanner or (rows[0]['center'] == 'CLB'
            and all(r['vendor'] in ('Philips','Siemens') and r['field'] in ('1.5','3')
                    for r in rows)),
            'Scanner match without verified grouping information')
    def ids(y):
        return np.array([i for i,r in enumerate(rows) if r['y'] == y
                         and (not usable or r['ok'])], int)

    pos, neg = ids(1), ids(0)
    def field(k):
        x = np.asarray([r[k] for r in rows])
        return x[pos, None], x[None, neg]

    a, b = field('age')
    gap = np.abs(a - b).astype(np.int64)
    for k in (('sex', 'field', 'vendor') if scanner else ('sex',)):
        u, v = field(k)
        gap[u != v] = -1
    gap[gap > 3] = -1
    n, years, _ = optimum(gap, np.zeros_like(gap), 1)
    out = dict(ad=len(pos), cn=len(neg), pairs=n, age_gap=years)
    if n < LIMIT:
        return dict(**out, doubled=None)
    left, right = field('ok')
    both = left & right
    terms = {'available':2*both.astype(int)}
    for k in ARMS:
        x = scores[k]
        l, r = x[pos, None], x[None, neg]
        terms[k] = np.where(both, 2*(l > r) + (l == r), 0)
    for name in COMPARISONS:
        one, two = name.split('-')
        terms[name] = terms[one] - terms[two]
    ranges = {}
    for k, points in terms.items():
        lo = optimum(gap, points, 1)
        hi = optimum(gap, points, -1)
        require(lo[:2] == hi[:2] == (n, years) and lo[2] <= hi[2],
                'Matching objectives changed')
        ranges[k] = [lo[2], hi[2]]
    return dict(**out, doubled=ranges)


def inputs(root):
    """Rebuild the raw ranking inputs only after both L1 fitting and report checks."""
    import torch
    from cortex.study import case_mix, center_audit, center_lock, center_report
    from cortex.study.overlap import read
    from cortex.study.prepare import digest

    torch.set_num_threads(2)
    folder = root/'center-training'
    twin = root/'center-training-repeat'
    lock, _, records, raw = center_lock.verify(root, folder)
    repeat = read(folder/'repeated.json')
    require(repeat['locks'] == [digest(d/'lock.json') for d in (folder,twin)]
            and repeat['scores_equal'] and repeat['calibrations_equal']
            and repeat['n'] == repeat['identical'] == 84 and repeat['controls'] == 42,
            'Exact training check missing')
    proof = case_mix.result(root)['method']
    require(proof['method']['lock'] == repeat['locks'][0], 'Lock mismatch')
    # Primary reconstruction and separately implemented clinical audit.
    cases = center_report.assemble(records, raw, lock['calibrations'])
    center_report.historical(root, cases, records)
    check = center_audit.reconstruct(records, raw, lock['calibrations'],
                                     center_audit.benchmark(root, records))
    centers = {}
    for name, size in (('COB',67), ('CLB',182)):
        rows = []
        ids = []
        case = cases[name]
        for item in records:
            o = item['origin']
            if o['center'] == name:
                rows.append({k:o[k] for k in ('center','y','age','sex','vendor','field')})
                rows[-1]['ok'] = item['accepted']
                ids.append(item['i'])
        require(len(rows) == len(set(ids)) == size and ids == case['ids']
                and np.array_equal([r['y'] for r in rows], check[name]['y'])
                and np.array_equal([r['age'] for r in rows], check[name]['age']),
                'Coverage or order changed')
        scores = {k:case['models'][k]['raw'] for k in ARMS}
        validate(rows, scores)
        for k,z in scores.items():
            require(np.array_equal(z, check[name]['models'][k][0], equal_nan=True),
                    'Raw ranking inputs disagree')
        centers[name] = rows, scores
    return centers, dict(source=proof['source'], audit=proof['audit'], method=proof['method'],
                         repeated=digest(folder/'repeated.json'),
                         code=digest(Path(__file__)), study='WHV-L10')


def analyze(centers, solve=design):
    results = {}
    for name, scanner in POOLS:
        rows, scores = centers[name]
        require(all(r['center'] == name for r in rows), 'Group label mismatch')
        for usable in (False, True):
            key = name + ('_scanner' if scanner else '') + ('_usable' if usable else '_all')
            results[key] = solve(rows, scores, scanner, usable)
    return results


def save(folder, name, result):
    from cortex.study.cache import private, write_json
    from cortex.study.overlap import read

    path = folder/name
    require(not folder.is_symlink() and not path.is_symlink()
            and not path.with_suffix('.next').is_symlink(), 'Unexpected output path')
    private(folder)
    if not path.exists():
        write_json(path, result)
    require(read(path) == result, 'Changed demographic matching report')


def run(root):
    data, stamp = inputs(root)
    original = analyze(data)
    # No algorithmic tie breaker or storage order may select the published value.
    reverse = {k:(rows[::-1], {n:z[::-1] for n,z in scores.items()})
               for k,(rows,scores) in data.items()}
    require(analyze(reverse) == original, 'Results changed with order')
    save(root/'center-training/results', 'matching.json', dict(method=stamp, pools=original))
    print('Matched six designs, with and without reversing the input order.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root.resolve(strict=True))
