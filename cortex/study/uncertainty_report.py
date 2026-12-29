"""WHV-L6. Separate sources for fitting, rank calibration and assessment.

Only the L1 single-group fits are used. No operating point is learned or
exported. Write aggregate counts and diagnostics in protected study storage.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path

import torch

from cortex.study import (center_capture as store, center_lock as seal, center_copies as copies,
                          center_report as base, center_sampling as sampling,
                          center_statistics as stats, uncertainty_sets as rules)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


PLAN = Path(__file__).resolve().parents[2]/'docs/whole-volume/uncertainty-transfer.md'
FOLDER = 'uncertainty-transfer'
CENTERS = ('Besga', 'COB', 'CLB')
COUNTS = {'Besga': (11, 21), 'COB': (45, 22), 'CLB': (75, 107)}  # CN, AD


def roster(rows, raw):
    """Check the source order once. Preserve that order through both comparisons."""
    require(base.prep.GROUPS == CENTERS and len(rows) == len(raw) and rows,
            'Missing source or omitted-group scores')
    seal.confirm_raw(rows, raw)
    keys = set()
    indices = {k: [] for k in CENTERS}
    for i, item in enumerate(rows):
        origin = item['origin']
        key = (origin['center'], origin['index'])
        require(key[0] in indices and key not in keys and
                type(item['i']) is int and i == item['i'] and
                rules.label(origin['y']) and type(item['accepted']) is bool,
                'Invalid reference, duplicate source record or changed ordering')
        keys.add(key)
        indices[key[0]].append(i)
        for mask, scores in raw[i].items():
            require(not int(mask) & sampling.group_key(key[0]), 'Training group in an output table')
            for arm, v in scores.items():
                require(type(v) is list and all(rules.finite(x) for x in v),
                        'Invalid omitted-group logit')
                if arm in base.models.ARMS:
                    require(all(float(torch.tensor(x, dtype=torch.float32)) == x for x in v),
                            'Unrecognized precision in stored neural outputs')
    sizes = {}
    for k, ids in indices.items():
        require(0 < len(ids) <= rules.LIMIT, 'Source missing or too large')
        labels = [rows[i]['origin']['y'] for i in ids]
        valid = [rows[i]['origin']['y'] for i in ids if rows[i]['accepted']]
        require(min(valid.count(0), valid.count(1)) >= 5, 'Too few calibration examples')
        sizes[k] = dict(total=[labels.count(y) for y in (0, 1)],
                        scored=[valid.count(y) for y in (0, 1)])
    return indices, sizes


def values(ids, rows, raw, train, arm):
    """Read the encodings for one excluded source without examining its labels."""
    require(arm in rules.KINDS and train in CENTERS, 'Unknown fit')
    mask = str(sampling.group_key(train))
    result = []
    for i in ids:
        source = rows[i]
        require(source['origin']['center'] != train and mask in raw[i],
                'Attempted use of training scores')
        row = raw[i][mask]
        require((arm in row) == source['accepted'], 'Imputed or missing excluded score')
        v = seal.value(row[arm]) if arm in row else None
        require(v is None or rules.finite(v), 'Invalid ensemble mean')
        result.append(v)
    return result


def assess(rows, raw, ids, sizes, arm, pct):
    by_order, pairs, agreements = [], {}, []
    focal = arm == 'V' and pct == 10
    for train, calibration, target in permutations(CENTERS):
        source = ids[calibration]
        people = ids[target]
        scores = values(source, rows, raw, train, arm)
        reference = [[x for i, x in zip(source, scores, strict=True)
                      if x is not None and rows[i]['origin']['y'] == y] for y in (0, 1)]
        test = values(people, rows, raw, train, arm)
        answers = rules.prediction_sets(reference, test, pct)
        # Only the comparison of fixed sets to references needs the target labels.
        group = {}
        for y, name in enumerate(rules.LABELS):
            part = [(i, s) for i, s in zip(people, answers, strict=True)
                    if rows[i]['origin']['y'] == y]
            indices = tuple(i for i, _ in part)
            v = tuple(s for _, s in part)
            count = sizes[calibration]['total'][y]
            out = rules.class_summary(v, y, count, len(reference[y]), pct, focal)
            require(out['total'] == sizes[target]['total'][y] and
                    out['scored'] == sizes[target]['scored'][y] and
                    out['calibration_scored'] == sizes[calibration]['scored'][y],
                    'A comparison dropped or introduced records')
            group[name] = out
            pairs.setdefault((target, y), []).append((train, calibration, indices, v))
        by_order.append(dict(train=train, calibration=calibration, assessed=target, classes=group))
    for site in CENTERS:
        paired = {}
        for y, name in enumerate(rules.LABELS):
            (a, b, first, x), (c, d, second, z) = pairs[site, y]
            require((a, b) == (d, c) and first == second, 'Unpaired group orderings')
            paired[name] = rules.agreement(x, z, y)
        agreements.append(dict(assessed=site, classes=paired))
    cells = [r['classes'][name] for r in by_order for name in rules.LABELS]
    require(len(by_order) == 6 and len(agreements) == 3 and
            sum(v['total'] for v in cells) == 2*len(rows), 'Expected two assessments per person')
    return dict(orders=by_order, agreement=agreements, aggregate=rules.aggregate(cells, focal))


def study(rows, raw):
    ids, sizes = roster(rows, raw)
    comparisons = {arm: {str(pct): assess(rows, raw, ids, sizes, arm, pct)
                         for pct in rules.ALLOWANCES} for arm in rules.KINDS}
    return dict(sizes=sizes, models=comparisons)


def inputs(root):
    home = root/base.train.FOLDER
    twin = root/(base.train.FOLDER+'-repeat')
    required = [p/name for p in (home, twin) for name in ('lock.json', 'omitted.json')]
    required.extend([home/'repeated.json', home/'results'/'clinical.json',
                     root/base.prep.INPUT/'index.json', root/'run'/'lock.json'])
    for mode in ('raw', 'model'):
        f = root/copies.FOLDER/(mode+'.json')
        required.append(f)
        require(f.is_file() and not f.is_symlink(), 'Missing copy check')
        receipt = read(f)
        require(receipt['method'] == copies.version(root, mode) and
                receipt['aggregate']['review'] == 0, 'Unresolved copy review')
    require(all(p.is_file() and not p.is_symlink() and
                p.resolve().is_relative_to(root.resolve()) for p in required),
            'Invalid study records')
    require(not (home/'omitted.json').samefile(twin/'omitted.json'), 'Reuse of omitted predictions')
    checked = read(home/'repeated.json')
    require(checked['locks'] == [digest(where/'lock.json') for where in (home, twin)]
            and checked['n'] == 84 and checked['controls'] == 42,
            'Wrong L1 repetition')
    source = dict(lock=checked['locks'][0], pilot=digest(root/'run/lock.json'),
                  code=digest(Path(base.__file__)), statistics=digest(Path(stats.__file__)),
                  repeats=stats.REPS)
    report = read(home/'results'/'clinical.json')
    require(report['method'] == source, 'Wrong L1 clinical study')
    signature = dict(version='WHV-L6', sources={str(p.relative_to(root)): digest(p) for p in required},
                     plan=digest(PLAN), code=digest(Path(__file__)), sets=digest(Path(rules.__file__)),
                     training=digest(Path(seal.__file__)), copies=digest(Path(copies.__file__)))
    return signature, checked, report


def verify_pair(checked, primary, other):
    lock, proof, rows, raw = primary
    second, confirmation, people, replicate = other
    require(rows == people and proof['controls'] == confirmation['controls'] and
            lock['method']['training'] == second['method']['training'],
            'Different L1 inputs or controls')
    require(checked['scores_equal'] is (raw == replicate) and
            checked['calibrations_equal'] is (lock['calibrations'] == second['calibrations']),
            'Repeat agreement differs from receipt')
    require(set(proof['fits']) == set(confirmation['fits']) and
            len(proof['fits']) == checked['n'] and
            sum(v['weights'] == confirmation['fits'][k]['weights']
                for k, v in proof['fits'].items()) == checked['identical'],
            'Repeat checkpoint count differs from receipt')
    return rows, raw, replicate


def run(root):
    torch.set_num_threads(2)
    require(root.is_dir() and not root.is_symlink(), 'Invalid protected directory')
    start, checked, prior = inputs(root)
    main, replica = [seal.verify(root, root/(base.train.FOLDER+suffix))
                     for suffix in ('', '-repeat')]
    rows, raw, replicate = verify_pair(checked, main, replica)
    require(len(rows) == 281 and base.flow(rows) == prior['flow'] and
            Counter((row['origin']['center'], row['origin']['y']) for row in rows) ==
            Counter({(group, y): COUNTS[group][y] for group in CENTERS for y in (0, 1)}),
            'Different L1 flow or source classes')
    original, repeat = study(rows, raw), study(rows, replicate)
    require((raw != replicate) or original == repeat, 'Different result on identical inputs')
    require(start == inputs(root)[0], 'Evidence changed during L6')
    path = root/FOLDER
    require(not path.is_symlink(), 'Bad result folder')
    private(path)
    result = dict(method=start, identical_fits=checked['identical'], scores_equal=raw == replicate,
                  summary=original, repeat_equal=original == repeat,
                  repeat=repeat if original != repeat else None)
    store.store(path/'summary.json', result)
    print('Checked 281 development records in six role assignments. Identical summaries:',
          result['repeat_equal'])


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('root', type=Path)
    run(arg.parse_args().root)
