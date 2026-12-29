"""WHV-L9. Hypothetical case mixes from the audited P1 three-outcome tables only."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from scipy.special import betaincinv
from scipy.stats import binom

# Planned AD, control, unavailable AD, unavailable control, in this order.
FIXED = {'COB': (22, 45, 0, 0), 'CLB': (107, 75, 17, 6)}
ROWS = (('tp', 'fn', 'ad_failures'), ('tn', 'fp', 'cn_failures'))
MIX = (50, 200, 500)
PER = 1000
TAIL = .05 / (2 * len(FIXED) * len(ROWS) * 3)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def cell(k, n):
    """Exact marginal limits with independent verification by binomial tails."""
    check(type(n) is int and type(k) is int and 0 <= k <= n and n > 0, 'Invalid cell')
    low = float(betaincinv(k, n-k+1, TAIL)) if k else 0.
    high = float(betaincinv(k+1, n-k, 1-TAIL)) if k < n else 1.
    if k:
        check(abs(binom.sf(k-1, n, low)-TAIL) < 1.e-12, 'Lower inversion')
    if k < n:
        check(abs(binom.cdf(k, n, high)-TAIL) < 1.e-12, 'Upper inversion')
    return (low, k/n, high)


def row(counts):
    check(len(counts) == 3 and all(type(i) is int and i >= 0 for i in counts),
          'Three outcome counts required')
    parts = [cell(i, sum(counts)) for i in counts]
    result = []
    for i, (a, x, b) in enumerate(parts):
        others = [t for j, t in enumerate(parts) if i != j]
        lo = max(a, 1-sum(t[2] for t in others))
        hi = min(b, 1-sum(t[0] for t in others))
        check(0 <= lo <= x <= hi <= 1, 'Inconsistent simultaneous bounds')
        result.append((lo, x, hi))
    return result


def conditional(good, bad):
    if good[1] + bad[1] == 0:
        return None
    # Each nontrivial binomial cell has a strictly positive upper endpoint.
    result = [v/(v+w) for v, w in zip(good, reversed(bad), strict=True)]
    check(0 <= result[0] <= result[1] <= result[2] <= 1, 'Predictive fraction outside limits')
    return result


def scenarios(ad, cn):
    """Expected numbers per 1,000 attempts. Never turn an unavailable result into a call."""
    rates = [row(ad), row(cn)]
    output = {}
    for cases in MIX:
        cells = {}
        exact = {}
        for names, counts, r, total in zip(
                ROWS, (ad, cn), rates, (cases, PER-cases), strict=True):
            for name, k, triple in zip(names, counts, r, strict=True):
                cells[name] = [p*total for p in triple]
                exact[name] = Fraction(k*total, sum(counts))
        check(sum(exact.values()) == PER, 'Wrong workload')
        for name, a, b in [('correct','tp','tn'), ('incorrect','fn','fp'),
                           ('unavailable','ad_failures','cn_failures')]:
            cells[name] = [x+y for x, y in zip(cells[a], cells[b], strict=True)]
            exact[name] = exact[a]+exact[b]
        check(exact['correct']+exact['incorrect']+exact['unavailable'] == PER,
              'Outcome imbalance')
        for name, a, b in [('ppv','tp','fp'), ('npv','tn','fn')]:
            cells[name] = conditional(cells[a], cells[b])
            den = exact[a]+exact[b]
            exact[name] = exact[a]/den if den else None
        for key, value in exact.items():
            item = cells[key]
            if value is None:
                check(item is None, 'A zero denominator has no predictive fraction')
            else:
                check(0 <= item[0] <= item[1] <= item[2] <= PER and
                      abs(item[1]-float(value)) < 1.e-10, 'Inconsistent projection')
        output[str(cases)] = cells
    return output


def summarize(groups, cutoff):
    check(number(cutoff) and 0 <= cutoff <= 1, 'Wrong P1 threshold')
    result = {}
    for name, expected in FIXED.items():
        block = groups[name]
        ad, cn, miss_ad, miss_cn = expected
        d = block['detail']['P1']['threshold']
        check(d is not None and number(d['threshold']) and d['threshold'] == cutoff,
              'Lost frozen cutoff')
        expected_counts = dict(ad=ad, cn=cn, ad_failures=miss_ad, cn_failures=miss_cn,
                               n=ad+cn, failed=miss_ad+miss_cn, scored=ad+cn-miss_ad-miss_cn)
        check(all(type(d[k]) is int and d[k] == v for k,v in expected_counts.items()) and
              all(type(block[k]) is int for k in ('ad','cn','people')) and
              (block['ad'],block['cn'],block['people']) == (ad,cn,ad+cn), 'Roster changed')
        rows = [[d[k] for k in names] for names in ROWS]
        check(all(type(v) is int and v >= 0 for r in rows for v in r) and
              list(map(sum, rows)) == [ad,cn], 'Three-way reconstruction failed')
        check(d['tp']+d['tn'] == d['correct'] and d['tp']+d['fp'] == d['positive'] and
              d['tn']+d['fn'] == d['negative'], 'Call counts disagree')
        for key, hit, calls in [('ppv','tp','positive'), ('npv','tn','negative')]:
            want = d[hit]/d[calls] if d[calls] else None
            check(d[key] == want and (want is None or number(d[key])), 'Original value changed')
        result[name] = scenarios(*rows)
    return result


def digest(path):
    check(path.is_file() and not path.is_symlink(), 'Expected a regular study file')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def result(root):
    folder = root/'center-training'
    source = folder/'results/clinical.json'
    audit = folder/'results/recheck.json'
    original = root/'run/lock.json'
    code = Path(__file__)
    first = digest(original)
    check(first == (root/'selection.sha256').read_text().strip(), 'Pilot lock mismatch')
    method = dict(lock=digest(folder/'lock.json'),pilot=first,
                  code=digest(code.with_name('center_report.py')),
                  statistics=digest(code.with_name('center_statistics.py')),repeats=10000)
    proof = dict(source=digest(source), audit=digest(audit), code=digest(code), method=method)
    record, verification, pilot = [json.loads(p.read_bytes()) for p in (source,audit,original)]
    check(pilot['candidate'] == 'E' and record['method'] == method == verification['method'] and
          verification['source'] == proof['source'] and
          verification['code'] == digest(code.with_name('center_audit.py')) and
          verification['records'] == 281 and verification['bootstrap_draws'] == 10000 and
          verification['benchmark_scores'] == 226 and
          verification['verified_summaries'] == 2507*(1+int(record['ages60to85'] is not None)),
          'Unverified P1 or L1 results')
    summary = summarize(record['results'],pilot['arms']['E']['calibration']['threshold'])
    check([digest(p) for p in (source,audit,original)] == [proof['source'],proof['audit'],first],
          'Inputs changed during the calculation')
    return dict(method=proof, status='hypothetical', per=PER, tail=TAIL,
                order=['lower','value','upper'], scenarios=summary)


def run(root):
    from cortex.study.cache import write_json

    root = root.resolve(strict=True)
    check(not root.is_relative_to(Path(__file__).resolve().parents[2]), 'Private work outside source')
    dest = root/'center-training/results/case-mix.json'
    check(dest.parent.resolve() == dest.parent and not dest.is_symlink()
          and not dest.with_suffix('.next').is_symlink(), 'Unexpected result location')
    report = result(root)
    if not dest.exists():
        write_json(dest,report)
    check(json.loads(dest.read_bytes()) == report, 'A previous projection changed')
    print('Rechecked six hypothetical workloads for the original Cortex threshold.')


if __name__ == '__main__':
    import os
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
