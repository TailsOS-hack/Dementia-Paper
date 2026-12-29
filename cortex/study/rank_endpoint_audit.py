"""WHV-L14 replay. Use explicit extreme placements, weighted ordered ranks and second moments."""
from __future__ import annotations

import argparse
from fractions import Fraction
from math import fsum, isfinite, lcm, sqrt
import os
from pathlib import Path
import numpy as np
import torch

from cortex.study import (center_audit as audit, center_capture, center_lock,
                          rank_endpoint_report as main)
from cortex.study.overlap import read
from cortex.study.prepare import require, digest


def second_moment(twice):
    """Partition two positions into equal, common row, common column or unrelated."""
    values = [[int(h) for h in r] for r in twice]
    m = len(values)
    n = len(values[0])
    require(m > 0 and n > 0 and all(len(v) == n for v in values), 'Nonrectangular table')
    avg2 = Fraction(sum(map(sum, values)), 2*m*n)**2
    single = Fraction(sum(q*q for row in values for q in row), 4*m*n)
    row = Fraction(sum(sum(r)**2 for r in values), 4*m*n*n)
    col = Fraction(sum(sum(c)**2 for c in zip(*values, strict=True)), 4*n*m*m)
    return (single + (n-1)*row + (m-1)*col + (m-1)*(n-1)*avg2) / (m*n) - avg2


def comparison(x, y):
    return int(x > y)-int(x < y)


def ordered(cases, controls, p, q):
    """Twice the wins at every draw by cumulative counts strictly below and at each case."""
    indices = np.argsort(controls, kind='stable')
    ordered_scores = controls[indices]
    cumulative = np.cumsum(q[indices], axis=0, dtype=np.int64)
    cumulative = np.vstack([np.zeros(p.shape[1], dtype=np.int64), cumulative])
    left = np.searchsorted(ordered_scores, cases, side='left')
    right = np.searchsorted(ordered_scores, cases, side='right')
    return np.sum(p * (cumulative[left]+cumulative[right]), axis=0, dtype=np.int64)


def extreme(z, label, sign):
    result = z[label].copy()
    result[np.isnan(result)] = sign * np.inf
    return result


def rebuilt(y, a, b, w):
    positive, negative = (y == 1), (y == 0)
    require(w.shape[0] == len(y) and np.array_equal(np.isfinite(a), np.isfinite(b))
            and not np.isinf(a).any() and not np.isinf(b).any(), 'Changed omission set')
    p, q = w[positive], w[negative]
    positive_known = positive & np.isfinite(a)
    negative_known = negative & np.isfinite(a)
    u, v = w[positive_known], w[negative_known]
    base = [ordered(t[positive_known], t[negative_known], u, v) for t in (a, b)]
    observed = 2*u.sum(axis=0, dtype=np.int64)*v.sum(axis=0, dtype=np.int64)
    obs = np.divide(base[0]-base[1], observed, out=np.full(observed.shape, np.nan), where=observed > 0)
    result = dict(observed=obs, denominator=2*len(p)*len(q))
    for name, sign in [('lower', -1), ('upper', 1)]:
        x, z = extreme(a, positive, sign), extreme(a, negative, -sign)
        xx, zz = extreme(b, positive, -sign), extreme(b, negative, sign)
        numerator = ordered(x, z, p, q) - ordered(xx, zz, p, q)
        table = [[comparison(i, j)-comparison(ii, jj) for j, jj in zip(z, zz, strict=True)]
                 for i, ii in zip(x, xx, strict=True)]
        require(sum(map(sum, table)) == numerator[0], 'Order and pair indicators differ')
        result[name] = numerator
        result[name+'_var'] = second_moment(table)
    return result


def verify_vector(v, report, variance=None):
    observations = sorted(float(x) for x in v[1:] if isfinite(x))
    m = len(observations)
    require(report['valid'] == m and set(report) == {'estimate', 'interval', 'valid', 'sd', 'exact_sd'},
            'Statistic availability changed')
    audit.equal(float(v[0]) if isfinite(v[0]) else None, report['estimate'])
    if m > 1:
        mean = fsum(observations)/m
        require(type(report['interval']) is list and len(report['interval']) == 2,
                'Missing percentile limits')
        for percent, limit in zip((25, 975), report['interval'], strict=True):
            audit.equal(audit.quantile(observations, percent), limit)
        audit.equal(sqrt(fsum((value-mean)**2 for value in observations)/m), report['sd'])
    else:
        require(report['interval'] is None and report['sd'] is None, 'Too few bootstrap outcomes')
    audit.equal(sqrt(variance) if variance is not None else None, report['exact_sd'])


def verify_group(members, report):
    count = len(members)
    base = lcm(*(part['denominator'] for part in members))
    require(set(report) == {'draws','positive','negative','spans_zero','metrics'} and
            set(report['metrics']) == {'observed','lower','upper'} and
            report['draws'] == len(members[0]['observed'])-1, 'Incorrect comparison roster')
    verify_vector(np.mean([p['observed'] for p in members], axis=0), report['metrics']['observed'])
    sign = {}
    for name in ('lower', 'upper'):
        denominator = count*base
        require(denominator <= np.iinfo(np.int64).max, 'Excessive verification denominator')
        v = sum(p[name]*(base//p['denominator']) for p in members)
        var = sum(p[name+'_var'] for p in members) / count**2
        verify_vector(v/denominator, report['metrics'][name], var)
        sign[name] = v[1:]
    require((sign['lower'] <= sign['upper']).all(), 'Incorrect endpoint order')
    above = sum(1 for i in sign['lower'] if i > 0)
    below = sum(1 for i in sign['upper'] if i < 0)
    require([above, below, report['draws']-above-below] ==
            [report[q] for q in ('positive','negative','spans_zero')], 'Sign counts differ')


def validate(rows, raw, recipes, results):
    require(set(results) == {'planned','through_intake'} and len(rows) == 281,
            'Incorrect analysis population')
    compared = 0
    for sample in ('planned','through_intake'):
        pieces = {}
        for j, g in enumerate(audit.GROUPS):
            where = [r['i'] for r in rows if r['origin']['center'] == g and
                     (sample == 'planned' or r.get('stage') != 'intake')]
            y = np.array([rows[i]['origin']['y'] for i in where])
            mask = str(7-audit.BITS[g])
            models = recipes[mask]['models']
            scores = {}
            for arm in ('A','B','E','V','J','R'):
                z = np.asarray([audit.scores(raw[i][mask].get(arm), models[arm])[0] for i in where])
                require(np.array_equal(np.isfinite(z), [rows[i]['accepted'] for i in where]),
                        'Different membership of supported records')
                scores[arm] = z
            w = audit.weights(y, 85791+j, 10_000)
            pieces[g] = {a+'-'+b:rebuilt(y, scores[a], scores[b], w) for a,b in main.PAIRS}
        groups = dict(Besga=['Besga'], COB=['COB'], CLB=['CLB'], brainlat=['COB','CLB'],
                      overall=['Besga','COB','CLB'])
        require(set(results[sample]) == set(groups), 'Extra center or missing comparison')
        for label, names in groups.items():
            values = results[sample][label]
            require(set(values) == {'B-A','E-B','V-E','V-R','V-J'}, 'Unexpected model list')
            for key, record in values.items():
                verify_group([pieces[g][key] for g in names], record)
                compared += 1
    return compared


def run(root):
    torch.set_num_threads(2)
    folder = root / main.FOLDER
    path = folder / 'summary.json'
    require(root.is_dir() and not root.is_symlink() and not folder.is_symlink() and
            path.is_file() and not path.is_symlink(), 'Untrusted result location')
    stamp = digest(path)
    report = read(path)
    proof, twin, _, _ = main.receipt(root)
    require(report['method'] == proof and report['repeat_equal'] is True and
            set(report) == {'method', 'repeat_equal', 'results'}, 'Wrong report specification')
    trials = [center_lock.verify(root, root / ('center-training'+tail)) for tail in ('','-repeat')]
    rows, raw, other = main.prior.check.verify_pair(twin, *trials)
    require(raw == other, 'L1 repeat scores differ')
    n = validate(rows, other, trials[1][0]['calibrations'], report['results'])
    require(n == 50 and digest(path) == stamp and proof == main.receipt(root)[0],
            'Incomplete verification')
    center_capture.store(folder/'recheck.json', dict(source=stamp, code=digest(Path(__file__)),
        helper=digest(Path(audit.__file__)), records=len(rows), comparisons=n, intervals=n*3,
        exact_variances=n*2, draws=10000))
    print('Verified', n*3, 'intervals,', n*2, 'exact resampling variances and', n, 'sets of signs.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    os.umask(0o077)
    run(p.parse_args().root)
