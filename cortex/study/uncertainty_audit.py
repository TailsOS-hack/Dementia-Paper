"""Independent WHV-L6 count audit. Python standard library only.

Reads the protected L1 roster and omitted predictions. It deliberately uses
no fitting, rank, summary, validation, tensor or numerical-library code from
the analysis. No individual result is written.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from functools import lru_cache
import hashlib
from itertools import permutations
import json
import math
import os
from pathlib import Path
import struct


CENTERS = ('Besga', 'COB', 'CLB')
MASK = {'Besga': '1', 'COB': '2', 'CLB': '4'}
EXPECTED = {'Besga': (11, 21), 'COB': (45, 22), 'CLB': (75, 107)}
NAMES = ('CN', 'AD')


def check(value):
    if not value:
        raise ValueError('Independent uncertainty check failed')


def file_hash(file):
    check(file.is_file() and not file.is_symlink())
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(file):
    check(file.is_file() and not file.is_symlink())
    return json.loads(file.read_bytes())


def f32(v):
    return struct.unpack('f', struct.pack('f', v))[0]


def score(vector):
    if vector is None:
        return None
    check(len(vector) in (1, 3) and all(type(x) in (float, int) and math.isfinite(x)
                                       for x in vector))
    if len(vector) == 1:
        return vector[0]
    check(all(f32(x) == x for x in vector))
    s = f32(f32(vector[0] + vector[1]) + vector[2])
    result = f32(s/3.)
    check(math.isfinite(result))
    return result


def assign(cn, ad, z, rate):
    if z is None:
        return 'failed'
    # Count strictly better margins. Reformulation avoids sorting or indexing.
    c = Fraction(sum(b < z for b in cn), len(cn)+1) < 1-rate
    a = Fraction(sum(b > z for b in ad), len(ad)+1) < 1-rate
    return {(True, False): 'CN', (False, True): 'AD',
            (False, False): 'empty', (True, True): 'both'}[c, a]


@lru_cache(maxsize=8192)
def cdf(x, n, stop):
    return math.fsum(math.comb(n, j)*x**j*(1.-x)**(n-j) for j in range(stop+1))


def check_rate(measure, a, n):
    check(measure['numerator'] == a and measure['denominator'] == n)
    if n == 0:
        check(a == 0 and measure['rate'] is None and measure['ci'] is None)
        return
    check(measure['rate'] == a/n)
    lo, hi = measure['ci']
    check(0 <= lo <= a/n <= hi <= 1)
    check(lo == 0 if a == 0 else abs(cdf(lo, n, a-1) - .975) < 1.e-11)
    check(hi == 1 if a == n else abs(cdf(hi, n, a) - .025) < 1.e-11)


def tail(n, m, k, h):
    """Recur on the number of assessment observations before calibration item k."""
    if k == 0:
        check(h == 0)
        return Fraction(1)
    weight = Fraction(1)
    all_weights = [weight]
    for j in range(m):
        weight *= Fraction((k+j)*(m-j), (j+1)*(n+m-k-j))
        all_weights.append(weight)
    return sum(all_weights[h:])/sum(all_weights)


def audit_cell(row, truth, predictions, eligible, n, rate, focal):
    h = len(predictions)
    m = h-predictions.count('failed')
    good, error = predictions.count(truth), predictions.count('AD' if truth == 'CN' else 'CN')
    ambiguous, empty = predictions.count('both'), predictions.count('empty')
    check(m == good+error+ambiguous+empty and m >= 5)
    k = math.floor(rate * (n+1))
    for field, value in dict(total=h, scored=m, failures=h-m, correct=good,
                             wrong=error, both=ambiguous, empty=empty,
                             calibration_total=eligible, calibration_scored=n, k=k,
                             forced=(k == 0), expected_inclusion=1-k/(n+1)).items():
        check(row[field] == value)
    check_rate(row['availability'], m, h)
    check_rate(row['inclusion'], m-error-empty, m)
    check_rate(row['singleton'], good+error, h)
    check_rate(row['correct_singleton'], good, h)
    check_rate(row['wrong_singleton'], error, h)
    check_rate(row['conditional_error'], error, good+error)
    check_rate(row['unresolved'], h-good-error, h)
    check(focal == ('reference_tail' in row))
    if focal:
        result = tail(n, m, k, error+empty)
        observed = row['reference_tail']
        check((result.numerator, result.denominator, float(result)) ==
              (observed['numerator'], observed['denominator'], observed['probability']))
        return result
    return None


def compare(record, source, truth, first, second):
    a = [i for i, t in source if t == truth]
    check(set(first) == set(second) == set(a))
    check(record['total'] == len(a))
    single = [{i for i in a if q[i] in NAMES} for q in (first, second)]
    double = single[0] & single[1]
    check({i for i in a if first[i] == 'failed'} == {i for i in a if second[i] == 'failed'})
    missed = sum(first[i] == 'failed' for i in a)
    good = sum(first[i] == second[i] == truth for i in double)
    bad = sum(first[i] == second[i] != truth for i in double)
    check_rate(record['same_correct'], good, len(a))
    check_rate(record['same_wrong'], bad, len(a))
    check_rate(record['opposed'], len(double)-good-bad, len(a))
    check_rate(record['one_unresolved'], len(single[0] ^ single[1]), len(a))
    check_rate(record['both_unresolved'], len(a)-len(single[0] | single[1])-missed, len(a))
    check_rate(record['failed'], missed, len(a))


def pooled(row, cells, tails):
    for key in ('availability', 'inclusion', 'singleton', 'correct_singleton',
                'wrong_singleton', 'unresolved', 'conditional_error'):
        rates = [t[key]['rate'] for t in cells if t[key]['rate'] is not None]
        v = row[key]
        check(v['defined'] == len(rates) and v['minimum'] == min(rates, default=None)
              and v['maximum'] == max(rates, default=None))
        if len(rates) == 12:
            check(abs(v['mean']-math.fsum(rates)/12) < 1.e-14)
        else:
            check(v['mean'] is None)
    check(row['forced'] == sum(v['k'] == 0 for v in cells))
    if tails:
        check(len(tails) == 12 and row['smallest_tail'] == float(min(tails))
              and row['twelve_row_bound'] == float(min(1, min(tails)*12)))
    else:
        check('smallest_tail' not in row and 'twelve_row_bound' not in row)


def sets_by_source(records, raw, training, group, method):
    values = {}
    for i, item in enumerate(records):
        if item['origin']['center'] != group:
            continue
        check(i == item['i'] and group != training and MASK[group] not in raw[i])
        vec = raw[i][MASK[training]].get(method)
        check((vec is not None) == item['accepted'])
        if vec is not None:
            check(len(vec) == (1 if method == 'J' else 3))
        values[i] = score(vec)
    return values


def verify(records, raw, summary):
    check(set(summary) == {'models', 'sizes'} and set(summary['models']) == set('VEBAJ'))
    check(len(raw) == len(records) and set(summary['sizes']) == set(CENTERS))
    sources = {}
    for group in CENTERS:
        source = [(i, NAMES[x['origin']['y']]) for i, x in enumerate(records)
                  if x['origin']['center'] == group]
        sources[group] = source
        totals = [sum(t == name for _, t in source) for name in NAMES]
        scored = [sum(t == name and records[i]['accepted'] for i, t in source) for name in NAMES]
        check(summary['sizes'][group] == dict(total=totals, scored=scored))
    check(sum(len(v) for v in sources.values()) == len(records))
    orders, paired, assignments = 0, 0, 0
    for model, pieces in summary['models'].items():
        check(set(pieces) == {'5', '10', '20'})
        for alpha, page in pieces.items():
            check(set(page) == {'aggregate', 'orders', 'agreement'})
            rate = Fraction(int(alpha), 100)
            focal = model == 'V' and alpha == '10'
            combinations = set(permutations(CENTERS))
            both = {(k, y): [] for k in CENTERS for y in NAMES}
            cells, tails = [], []
            for data in page['orders']:
                tr, ca, tg = data['train'], data['calibration'], data['assessed']
                check((tr, ca, tg) in combinations)
                combinations.remove((tr, ca, tg))
                values = sets_by_source(records, raw, tr, ca, model)
                by_class = [[values[i] for i, truth in sources[ca] if truth == name
                             and values[i] is not None] for name in NAMES]
                test = sets_by_source(records, raw, tr, tg, model)
                output = {i: assign(*by_class, z, rate) for i, z in test.items()}
                assignments += len(output)
                check(set(data['classes']) == set(NAMES))
                for y, truth in enumerate(NAMES):
                    section = {i: output[i] for i, t in sources[tg] if t == truth}
                    both[tg, truth].append(section)
                    row = data['classes'][truth]
                    n = len(by_class[y])
                    count = sum(t == truth for _, t in sources[ca])
                    q = audit_cell(row, truth, list(section.values()), count, n, rate, focal)
                    if q is not None:
                        tails.append(q)
                    cells.append(row)
                    orders += 1
            check(not combinations and len(cells) == 12)
            pooled(page['aggregate'], cells, tails)
            check(sorted(row['assessed'] for row in page['agreement']) == sorted(CENTERS))
            for data in page['agreement']:
                tg = data['assessed']
                check(set(data['classes']) == set(NAMES))
                for truth, row in data['classes'].items():
                    check(len(both[tg, truth]) == 2)
                    compare(row, sources[tg], truth, *both[tg, truth])
                    paired += 1
    check(orders == 180 and paired == 90 and assignments == 30*len(records))
    return dict(class_rows=orders, paired_rows=paired, assignments=assignments)


def evidence(root):
    target = root/'uncertainty-transfer'
    study = target/'summary.json'
    document = load(study)
    method = document['method']
    check(method['version'] == 'WHV-L6' and not target.is_symlink())
    here = Path(__file__).resolve().parent
    for key, stem in (('code', 'uncertainty_report'), ('sets', 'uncertainty_sets'),
                      ('training', 'center_lock'), ('copies', 'center_copies')):
        check(method[key] == file_hash(here/(stem+'.py')))
    check(method['plan'] == file_hash(here.parents[1]/'docs/whole-volume/uncertainty-transfer.md'))
    locks = []
    expected = {'center-development/index.json', 'run/lock.json', 'center-copies/raw.json',
                'center-copies/model.json', 'center-training/repeated.json',
                'center-training/results/clinical.json'}
    for folder in ('center-training', 'center-training-repeat'):
        expected.update(folder+'/'+k+'.json' for k in ('lock', 'omitted'))
        lock = root/folder/'lock.json'
        receipt = root/(folder+'-selection.sha256')
        check(receipt.is_file() and not receipt.is_symlink())
        locks.append(file_hash(lock))
        check(locks[-1] == receipt.read_text().strip())
        check(load(lock)['outputs'] == file_hash(lock.parent/'omitted.json'))
    check(set(method['sources']) == expected)
    for path in expected:
        loc = root/path
        check(loc.resolve().is_relative_to(root.resolve()) and
              method['sources'][path] == file_hash(loc))
    repetition = load(root/'center-training/repeated.json')
    check(repetition['locks'] == locks and repetition['n'] == 84 and repetition['controls'] == 42)
    check(repetition['identical'] == document['identical_fits'] and
          repetition['scores_equal'] is document['scores_equal'])
    for mode in ('raw', 'model'):
        check(load(root/'center-copies'/(mode+'.json'))['aggregate']['review'] == 0)
    method_l1 = load(root/'center-training/results/clinical.json')['method']
    check(method_l1 == dict(lock=locks[0], pilot=method['sources']['run/lock.json'],
                            repeats=10000, code=file_hash(here/'center_report.py'),
                            statistics=file_hash(here/'center_statistics.py')))
    return dict(source=file_hash(study), audit=file_hash(Path(__file__))), document


def run(root):
    os.umask(0o077)
    start, doc = evidence(root)
    records = load(root/'center-development/index.json')['records']
    check(len(records) == 281)
    for k in CENTERS:
        check(tuple(doc['summary']['sizes'][k]['total']) == EXPECTED[k])
    first, other = [load(root/name/'omitted.json') for name in
                    ('center-training', 'center-training-repeat')]
    check(doc['scores_equal'] is (first == other))
    check(doc['repeat_equal'] is (doc['repeat'] is None))
    check(doc['repeat'] != doc['summary'] and (first != other or doc['repeat_equal']))
    primary = verify(records, first, doc['summary'])
    repeated = verify(records, other, doc['summary'] if doc['repeat_equal'] else doc['repeat'])
    check(primary == repeated and evidence(root) == (start, doc))
    path = root/'uncertainty-transfer/audit.json'
    check(not path.is_symlink())
    item = dict(method=start, primary=primary, repeated=repeated)
    if not path.exists():
        temp = path.with_suffix('.new')
        with temp.open('x') as f:
            json.dump(item, f, allow_nan=False, indent=2, sort_keys=True)
            f.write('\n')
        temp.replace(path)
    check(load(path) == item)
    print('Two L6 calculations verified independently. Each:', primary)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    run(cli.parse_args().root)
