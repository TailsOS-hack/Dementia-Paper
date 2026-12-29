"""WHV-L4. Verify locked development results before checking cutoff feasibility."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.study import (operating_limits as limits, center_lock as seal,
                          center_report as base, center_statistics as stats,
                          transformer_report as transfer, local_report as local,
                          center_capture as audit)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


PLAN = Path(__file__).resolve().parents[2]/'docs/whole-volume/operating-limits.md'
ROOT = 'operating-limits'
CENTERS = ('Besga', 'COB', 'CLB')
COUNTS = {'Besga': (21, 11), 'COB': (22, 45), 'CLB': (107, 75)}
FAMILIES = {'L1': seal.ALL_KINDS, 'L3': local.METHODS, 'T2': transfer.head.ARMS}


def receipts(root):
    home = root/base.train.FOLDER
    twin = root/(base.train.FOLDER+'-repeat')
    checked = read(home/'repeated.json')
    require(checked['locks'] == [digest(where/'lock.json') for where in (home, twin)]
            and checked['n'] == 84 and checked['controls'] == 42,
            'Inconsistent repetition or lock')
    prior = dict(lock=checked['locks'][0], pilot=digest(root/'run/lock.json'),
                 code=digest(Path(base.__file__)), statistics=digest(Path(stats.__file__)),
                 repeats=stats.REPS)
    records = {
        'L1': (home/'results'/'clinical.json', prior),
        'L3': (root/local.job.FOLDER/'results'/'clinical.json', local.version(root)),
        'T2': (root/transfer.fit.FOLDER/'results'/'summary.json', transfer.signature(root))
    }
    hashes, documents = {}, {}
    for k, (file, method) in records.items():
        hashes[k] = digest(file)
        documents[k] = read(file)
        require(documents[k]['method'] == method and digest(file) == hashes[k],
                'Unverified clinical comparison')
    meta = dict(plan=digest(PLAN), report=digest(Path(__file__)), inputs=hashes,
                repetition=digest(home/'repeated.json'),
                bounds=digest(Path(limits.__file__)), checks=digest(Path(limits.statistics.__file__)))
    return meta, documents


def load(root):
    home = root/base.train.FOLDER
    locked, _, records, raw = seal.verify(root, home)
    original = base.assemble(records, raw, locked['calibrations'])
    base.historical(root, original, records)
    local_cases = local.assemble(records, local.job.check(root), original)
    inputs, features = transfer.data.fetch(root)
    require(all(x['origin'] == y['origin'] and (not y['accepted'] or x['accepted'])
                for x, y in zip(records, inputs, strict=True)), 'Source mismatch')
    other = transfer.assemble(inputs, features, transfer.fit.confirmed(root), original)
    return {'L1': original, 'T2': other, 'L3': local_cases}


def validate(y, table, report, arm):
    raw, prob = stats.probabilities(table)
    detail = report['detail'][arm]
    have, scored = np.isfinite(raw), np.isfinite(prob)
    require(len(y) == len(raw) == report['people'] == detail['n'] and
            (int(y.sum()), int((1-y).sum())) == (report['ad'], report['cn']) and
            (int(have.sum()), int(scored.sum())) == (detail['raw_scored'], detail['calibrated']),
            'Unverified denominator')
    require(detail['scores'] == stats.score_details(y, table), 'Unverified score summaries')
    valid = raw[have]
    value = limits.statistics.auc(y[have], valid)
    require(report['models'][arm]['auroc']['estimate'] == value, 'Ranking mismatch')
    cut = table['threshold']
    observed = detail['threshold']
    actual = report['models'][arm]['balanced_accuracy']['estimate']
    if cut is None:
        require(observed is None and actual is None, 'Imputed decision on missing rule')
        return
    require(0 <= cut <= 1 and observed is not None and observed['threshold'] == cut,
            'Decision rule mismatch')
    hit = scored & ((prob >= cut) == y)
    correct = [int(hit[y == c].sum()) for c in (0, 1)]
    sizes = [int((y == c).sum()) for c in (0, 1)]
    rates = [k/n for k, n in zip(correct, sizes, strict=True)]
    require(correct == [observed['tn'], observed['tp']] and
            rates == [observed['specificity'], observed['sensitivity']] and
            sum(rates)/2 == actual, 'Reconstructed rates disagree')


def one(groups, key, *, shared=False):
    require((len(groups) == 1 and not shared) or
            (len(groups) == 2 and shared and key == 'P1' and set(groups) == set(CENTERS[1:])),
            'Only original P1 can share a threshold between the two new groups')
    tables = [v['models'][key] for v in groups.values()]
    cut = tables[0]['threshold']
    require(all(row['threshold'] == cut for row in tables), 'Different original cutoffs')
    values = {k: [(v['y'], v['models'][key][k]) for v in groups.values()]
              for k in ('raw', 'p')}
    raw = limits.analyze(values['raw'])
    prob = limits.analyze(values['p'], None if cut is None else float(cut))
    comparison = limits.coarsening([(m['raw'], m['p']) for m in tables])
    same = all(np.array_equal(np.isfinite(m['raw']), np.isfinite(m['p'])) for m in tables)
    if same and not any(comparison[k] for k in ('collapsed', 'split_ties', 'reversed')):
        require(all(raw[k] == prob[k] for k in raw if k not in ('operating_loss', 'locked')),
                'Order-preserving map changed a bound')
    return dict(raw=raw, calibrated=prob, comparison=comparison, same_coverage=bool(same))


def summarize(datasets, documents):
    require(set(datasets) == set(documents) == set(FAMILIES), 'Missing development family')
    output = {}
    ids = [i for group in datasets['L1'].values() for i in group['ids']]
    require(sorted(ids) == list(range(sum(sum(counts) for counts in COUNTS.values()))),
            'Duplicate or absent released record')
    for source, names in FAMILIES.items():
        cases = datasets[source]
        require(set(cases) == set(CENTERS), 'Incomplete center set')
        rows = output[source] = {}
        for name in CENTERS:
            people = cases[name]
            center = documents[source]['results'][name]
            y = people['y']
            original = datasets['L1'][name]
            require(len(people['ids']) == len(y) == len(people['age']) and
                    people['ids'] == original['ids'] and np.array_equal(y, original['y'])
                    and np.array_equal(people['age'], original['age']) and
                    (int((y == 1).sum()), int((y == 0).sum())) == COUNTS[name],
                    'Different population or pairing')
            include = list(names)
            if source == 'L1' and name != 'Besga':
                include.append('P1')
            require(('P1' in people['models']) == ('P1' in include),
                    'Unexpected evaluation on reference training data')
            rows[name] = {}
            for arm in include:
                table = people['models'][arm]
                validate(y, table, center, arm)
                result = one({name: people}, arm)
                fixed = center['detail'][arm]['threshold']
                expected = (None if fixed is None else min(fixed['sensitivity'], fixed['specificity']))
                require(result['calibrated']['locked'] == expected, 'Fixed score changed')
                rows[name][arm] = result
    primary = one({name: datasets['L1'][name] for name in CENTERS[1:]}, 'P1', shared=True)
    for scale in ('raw', 'calibrated'):
        parts = [output['L1'][name]['P1'][scale] for name in CENTERS[1:]]
        check = primary[scale]
        for k, source in [('separate_limit', 'common_limit'), ('coverage_limit', 'coverage_limit')]:
            require(check[k] == min(p[source] for p in parts), 'Cross-center maximum mismatch')
        if scale == 'calibrated':
            require(check['locked'] is not None and check['locked'] ==
                    min(part['locked'] for part in parts), 'Shared cutoff mismatch')
    return dict(deployed=primary, separate=output)


def run(root):
    torch.set_num_threads(2)
    method, documents = receipts(root)
    cases = load(root)
    summary = summarize(cases, documents)
    require(receipts(root)[0] == method, 'Evidence changed during recheck')
    target = root/ROOT
    private(target)
    audit.store(target/'summary.json', dict(method=method, summary=summary))
    print('Verified common-scale and per-group development limits. No new decision rule.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    run(cli.parse_args().root)
