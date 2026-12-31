"""WHV-L16. CPU replay, calibration checks, analytic signed fields and independent counts."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_audit as original, center_explain as explanation,
                          group_lock as lock, group_report as reported, group_train as train)
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


ARMS = ('E', 'V', 'AdaptiveE', 'AdaptiveV')
MIX = (('AdaptiveE', 'E'), ('AdaptiveV', 'V'))


def rules(rows, raw, cuts):
    require(set(cuts) == {'3', '5', '6', '7'}, 'Calibration subset changed')
    checked = 0
    for k, spec in cuts.items():
        mask = int(k)
        pairs = [[i, mask-original.BITS[r['origin']['center']]] for i, r in enumerate(rows)
                 if mask & original.BITS[r['origin']['center']]]
        require(spec['source'] == pairs and spec['mask'] == mask and
                set(spec['models']) == set(ARMS), 'Contamination of calibration')
        for name, policy in spec['models'].items():
            labels = [rows[i]['origin']['y'] for i, _ in pairs]
            z, p = zip(*(original.scores(raw[i][str(m)].get(name), policy)
                         for i, m in pairs), strict=True)
            supported = [(v, y) for v, y in zip(z, labels, strict=True) if math.isfinite(v)]
            require([policy[h] for h in ('n', 'ad', 'available', 'positive_available')] ==
                    [len(labels), sum(labels), len(supported), sum(y for v, y in supported)],
                    'Different calibration inputs')
            target, secondary = original.operating(labels, p)
            require((target, secondary) == (policy['threshold'], policy['balanced']),
                    'Threshold or tie break drift')
            if policy['slope'] is None:
                require(policy['offset'] is target is secondary is None, 'Decision without scaling')
            else:
                values, y = zip(*supported, strict=True)
                original.certificate(values, y, policy['slope'], policy['offset'])
                require(policy['failure'] == (None if target is not None else 'infeasible threshold'),
                        'Incorrect infeasibility record')
            checked += 1
    return checked


def resample(rng, y, count):
    """Reconstruct the PCG64 draws as flattened indices, then tabulate with bincount."""
    result = np.ones((len(y), count+1), dtype=np.int32)
    for label in (0, 1):
        ids = np.flatnonzero(y == label)
        n = len(ids)
        simulated = rng.integers(0, n, size=count*n).reshape(count, n)
        codes = simulated + np.arange(count)[:, None]*n
        result[ids, 1:] = np.bincount(codes.ravel(), minlength=n*count).reshape(count, n).T
    return result


def entries(values, table):
    keys = [a+'-'+b for a, b in MIX]
    require(set(table['models']) == set(ARMS) and set(table['contrasts']) == set(keys),
            'Unexpected models or contrasts')
    total = 0
    for name in [*ARMS, *keys]:
        if name in values:
            metrics = values[name]
            target = table['models'][name]
        else:
            a, b = name.split('-')
            metrics = {k: v-values[b][k] for k, v in values[a].items()}
            target = table['contrasts'][name]
        require(set(metrics) == set(target), 'Changed comparison measures')
        for k, series in metrics.items():
            original.summary(series, target[k])
            total += 1
    return total


def statistics(rows, raw, cuts, result, reps=10_000):
    require(set(result) == {'Besga', 'CLB', 'COB', 'overall'}, 'Different center set')
    rng = np.random.Generator(np.random.PCG64(160031))
    all_stats = []
    total = 0
    for group in ('Besga', 'COB', 'CLB'):
        record = result[group]
        key = str(7-original.BITS[group])
        ids = [i for i, r in enumerate(rows) if r['origin']['center'] == group]
        y = np.array([rows[i]['origin']['y'] for i in ids], int)
        age = np.array([rows[i]['origin']['age'] for i in ids], float)
        require([record[h] for h in ('n', 'ad', 'cn')] == [len(ids), sum(y), len(ids)-sum(y)]
                and set(record['detail']) == set(ARMS), 'Different population for an omitted center')
        weights = resample(rng, y, reps)
        values = {}
        for name in ARMS:
            spec = cuts[key]['models'][name]
            z, p = np.asarray([original.scores(raw[i][key].get(name), spec) for i in ids]).T
            evidence = record['detail'][name]
            values[name] = original.metrics(y, age, weights, z, p, spec, evidence)
            calls = z >= 0
            for a, rate in ((1, 'sensitivity'), (0, 'specificity')):
                correct = (y == a) & np.isfinite(z) & (calls == a)
                require(np.array_equal(weights[correct].sum(0)/sum(y == a),
                                       values[name]['zero_rule_'+rate]),
                        'Caller used an incorrect class denominator or cutoff')
        total += entries(values, record)
        all_stats.append(values)
    average = {}
    for name in ARMS:
        average[name] = {k: sum(v[name][k] for v in all_stats)/3 for k in all_stats[0][name]}
        low = np.ones(reps+1)
        for group in all_stats:
            for side in ('zero_rule_specificity', 'zero_rule_sensitivity'):
                low = np.minimum(low, group[name][side])
        average[name]['minimum'] = low
    return total + entries(average, result['overall'])


def criteria(table, recorded):
    groups = [table[c] for c in ('Besga', 'COB', 'CLB')]
    result = table['overall']['contrasts']['AdaptiveE-E']
    ci = result['minimum']['ci']
    conditions = dict(positive_minimum=ci is not None and ci[0] > 0,
                      mean_preserved=result['zero_rule_balanced_accuracy']['estimate'] >= 0,
                      both_classes=not any(d['detail']['AdaptiveE']['zero']['collapsed'] for d in groups),
                      ranking=all(v is not None and v >= -.02 for v in
                                  [d['contrasts']['AdaptiveE-E']['auroc']['estimate'] for d in groups]),
                      coverage=all(d['models']['E']['coverage']['estimate'] ==
                                   d['models']['AdaptiveE']['coverage']['estimate'] for d in groups))
    require(conditions == recorded, 'Changed recommendation criteria')


@torch.no_grad()
def fields(root, repeat, rows, raw, cuts, proof, previous, hashes):
    folder = reported.path_of(root, repeat)
    out = train.folder(root, repeat)
    old = root/('center-training-repeat' if repeat else 'center-training')
    models = {str(m): lock.load(out, old, rows, proof, previous, m) for m in range(1, 7)}
    passes = maps = 0
    worst = 0.
    for i, (row, doc, token) in enumerate(zip(rows, raw, hashes, strict=True)):
        receipt = folder/f'{i:03}.json'
        f = folder/f'{i:03}.npy'
        if not row['accepted']:
            require(token is None and not receipt.exists() and not f.exists()
                    and all(not v for v in doc.values()), 'Prediction for excluded image')
            continue
        require(not receipt.is_symlink() and not f.is_symlink() and digest(receipt) == token,
                'Unverified signed field receipt')
        item = read(receipt)
        held = str(7-original.BITS[row['origin']['center']])
        require(item['tensor'] == row['tensor'] and item['index'] == i and item['heldout'] == held
                and item['array'] == digest(f) and f.stat().st_size <= 4_500_000,
                'Wrong attribution input')
        signed = np.load(f, allow_pickle=False)
        require(signed.shape == (2, 64, 64, 64) and np.isfinite(signed).all(),
                'Incorrect signed field dimensions')
        x = torch.from_numpy(train.base.tensor(root, row)).unsqueeze(0)
        for key, cell in doc.items():
            require(set(cell) == set(ARMS) and not int(key) & original.BITS[row['origin']['center']],
                    'Model used its own source for training')
            for arm, seeds in cell.items():
                members = models[key][arm]
                outputs = [m(x, capture=True) for m in members]
                require([float(z.item()) for z, h in outputs] == seeds, 'CPU prediction mismatch')
                passes += len(members)
                if key != held or arm not in ('AdaptiveE', 'AdaptiveV'):
                    continue
                spec = cuts[key]['models'][arm]
                raw_score, p = original.scores(seeds, spec)
                detail = item['metadata'][arm]
                predicted = None if spec['threshold'] is None else bool(p >= spec['threshold'])
                require(item['raw'][arm] == seeds and detail['score'] ==
                        dict(raw=raw_score, p=p, call=predicted) and 0 <= detail['parity'] <= 1e-6,
                        'Changed explanation score')
                ref = sum(explanation.independent(m, h, p, spec['slope'])
                          for m, (_, h) in zip(members, outputs, strict=True))
                error = float(np.abs(ref-signed[('AdaptiveE', 'AdaptiveV').index(arm)]).max())
                require(error <= 1e-6 and abs(detail['error']-error) <= 1e-12 and
                        abs(detail['peak']-float(np.abs(ref).max())) <= 1e-12, 'Field mismatch')
                worst = max(worst, error)
                maps += 1
        if (i+1) % 30 == 0:
            print('L16 · CPU audit', 'repeat' if repeat else 'first', i+1, 'of', len(rows), flush=True)
    require(passes == 258*36 and maps == 516, 'Incomplete CPU replay')
    return dict(outputs=passes, fields=maps, maximum_error=worst)


def verify(root):
    torch.set_num_threads(2)
    out = root/reported.OUT
    digest_before = digest(out/'summary.json')
    doc = read(out/'summary.json')
    require(doc['method'] == reported.identity(root) == read(out/'method.json'),
            'Unbound results')
    verification = {}
    previous_run = None
    for repeat, label in ((False, 'first'), (True, 'repeat')):
        rows, raw, cuts, proof, prior = lock.verify(root, repeat)
        record = doc[label]
        n_rules = rules(rows, raw, cuts)
        n_metrics = statistics(rows, raw, cuts, record['results'])
        criteria(record['results'], record['criteria'])
        counts = fields(root, repeat, rows, raw, cuts, proof, prior, record['fields'])
        verification[label] = dict(calibrations=n_rules, estimates=n_metrics, **counts)
        if previous_run is not None:
            require(doc['scores_equal'] == (raw == previous_run[0]) and
                    doc['rules_equal'] == (cuts == previous_run[1]), 'Incorrect repeat claim')
        previous_run = raw, cuts
    require(digest(out/'summary.json') == digest_before, 'Changed results')
    store(out/'recheck.json', packed(dict(source=digest_before, results=verification,
        verifier=digest(Path(__file__)), calculations=digest(Path(original.__file__)))))
    print('L16 · independent development and CPU audit complete.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    verify(cli.parse_args().root)
