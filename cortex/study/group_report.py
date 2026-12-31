"""WHV-L16. Paired source-omitted comparison and full-volume attribution checks."""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_explain as explain, center_report as baseline,
                          center_sampling as sampling, center_statistics as stats,
                          group_lock as lock, group_train as train)
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


OUT = 'adaptive-results'
SEED = 160031
REPS = 10_000
PAIRS = (('AdaptiveE', 'E'), ('AdaptiveV', 'V'))
GROUPS = ('Besga', 'COB', 'CLB')


def draws(rng, y, reps):
    require(set(y) == {0, 1} and 1 <= reps <= REPS and len(y) < 30000,
            'Invalid resampling population')
    weights = np.zeros((1+reps, len(y)), dtype=np.int16)
    weights[0] = 1
    for case in (0, 1):
        ix = np.flatnonzero(y == case)
        chosen = ix[rng.integers(len(ix), size=(reps, len(ix)))]
        np.add.at(weights, (np.arange(1, reps+1)[:, None], chosen), 1)
        require(np.all(weights[:, ix].sum(1) == len(ix)), 'Missing class or wrong count')
    return weights


def subsets(rows, raw, calibration):
    output = {}
    for g in GROUPS:
        key = str(7 ^ sampling.group_key(g))
        ids = [i for i, row in enumerate(rows) if row['origin']['center'] == g]
        require(ids and not set(ids) & {i for i, m in calibration[key]['source']},
                'Omitted source used for calibration')
        targets = [rows[i]['origin'] for i in ids]
        models = {}
        for name in lock.ALL:
            values = [raw[i][key].get(name) for i in ids]
            spec = calibration[key]['models'][name]
            model = baseline.decode(values, spec)
            valid = np.isfinite(model['raw'])
            require(np.array_equal(valid, [rows[i]['accepted'] for i in ids]),
                    'Failed cases excluded or assigned a prediction')
            z, boundary = stats.decision(model, 'zero')
            require(np.array_equal(z[valid] >= boundary, model['raw'][valid] >= 0),
                    'Raw zero decision changed after transformation')
            models[name] = model
        output[g] = dict(y=np.array([v['y'] for v in targets]),
                         age=np.array([v['age'] for v in targets]), models=models)
    return output


def summarize(cases, reps=REPS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    grouped, result = {}, {}
    for g in GROUPS:
        data = cases[g]
        y = data['y']
        w = draws(rng, y, reps)
        models = {}
        detail = {}
        for name in lock.ALL:
            models[name], detail[name] = stats.assess(y, data['age'], data['models'][name], w)
        result[g] = dict(**stats.summarize(models, PAIRS), detail=detail,
                         n=len(y), ad=int(y.sum()), cn=int(len(y)-y.sum()))
        grouped[g] = models
    avg = stats.average(grouped, GROUPS)
    for name in lock.ALL:
        rates = [grouped[g][name]['zero_rule_'+k] for g in GROUPS
                 for k in ('sensitivity','specificity')]
        avg[name]['minimum'] = np.min(rates, axis=0)
    result['overall'] = stats.summarize(avg, PAIRS)
    return result


def criteria(results):
    contrast = results['overall']['contrasts']['AdaptiveE-E']
    interval = contrast['minimum']['ci']
    models = [results[g]['detail']['AdaptiveE']['zero'] for g in GROUPS]
    return dict(positive_minimum=bool(interval is not None and interval[0] > 0),
                mean_preserved=contrast['zero_rule_balanced_accuracy']['estimate'] >= 0,
                ranking=all((a := results[g]['contrasts']['AdaptiveE-E']['auroc']['estimate'])
                            is not None and a >= -.02 for g in GROUPS),
                coverage=all(results[g]['contrasts']['AdaptiveE-E']['coverage']['estimate'] == 0
                             for g in GROUPS),
                both_classes=all(v['positive'] > 0 and v['negative'] > 0 for v in models))


def path_of(root, repeat):
    return root/OUT/('repeat' if repeat else 'first')


def maps(root, repeat, rows, raw, cuts, proof, previous):
    directory = path_of(root, repeat)
    require(not directory.is_symlink() and not directory.parent.is_symlink(), 'Linked map folder')
    private(directory)
    out = train.folder(root, repeat)
    old = root/('center-training-repeat' if repeat else 'center-training')
    predictors = {}
    for mask in (3, 5, 6):
        all_models = lock.load(out, old, rows, proof, previous, mask)
        spec = cuts[str(mask)]['models']
        predictors[str(mask)] = {k: explain.Predictor(all_models[k], k[-1], spec[k])
                                 for k in lock.ADAPT}
    cases = []
    for i, r in enumerate(rows):
        entry = directory/f'{i:03}.json'
        path = directory/f'{i:03}.npy'
        require(not entry.is_symlink() and not path.is_symlink(), 'Linked map receipt')
        if not r['accepted']:
            require(not entry.exists() and not path.exists(), 'Unexpected map on rejected scan')
            cases.append(None)
            continue
        key = str(7 ^ sampling.group_key(r['origin']['center']))
        expected = {k: raw[i][key][k] for k in lock.ADAPT}
        if not entry.exists():
            x = train.base.tensor(root, r)
            pairs = []
            stats_by_model = {}
            for k, p in predictors[key].items():
                observation, signed = explain.inspect(p, x, expected[k], i)
                item = observation['map']
                require(item is not None and signed.shape == (64,)*3 and np.isfinite(signed).all()
                        and item['parity'] <= 1e-6 and item['error'] <= 1e-6,
                        'Map check unavailable or outside tolerance')
                pairs.append(signed)
                stats_by_model[k] = dict(score=observation['full'], parity=item['parity'],
                                         error=item['error'], peak=item['peak'])
            buf = io.BytesIO()
            np.save(buf, np.stack(pairs), allow_pickle=False)
            store(path, buf.getvalue())
            store(entry, packed(dict(index=i, heldout=key, raw=expected, tensor=r['tensor'],
                                     metadata=stats_by_model, array=digest(path))))
        report = read(entry)
        require(report['index'] == i and report['heldout'] == key and
                report['tensor'] == r['tensor'] and report['raw'] == expected and
                digest(path) == report['array'], 'Unsigned or altered attribution')
        cases.append(digest(entry))
        if (i+1) % 20 == 0:
            print('L16 · signed maps', 'repeat' if repeat else 'first', i+1, 'of', len(rows),
                  flush=True)
    return cases


def identity(root):
    return dict(study='WHV-L16', plan=digest(train.PLAN),
                inputs=[digest(train.folder(root, r)/'lock.json') for r in (False, True)],
                repeated=digest(train.folder(root, False)/'repeated.json'),
                source=digest(Path(__file__)), stats=digest(Path(stats.__file__)),
                explain=digest(Path(explain.__file__)), seed=SEED, reps=REPS)


def run(root):
    torch.set_num_threads(2)
    out = root/OUT
    private(out)
    proof = identity(root)
    store(out/'method.json', packed(proof))
    report = {}
    pairs = []
    for repeat in (False, True):
        rows, raw, cuts, completed, previous = lock.verify(root, repeat)
        pairs.append((raw, cuts))
        table = summarize(subsets(rows, raw, cuts))
        fields = maps(root, repeat, rows, raw, cuts, completed, previous)
        require(len(fields) == 281 and sum(item is not None for item in fields) == 258,
                'Different number of supported maps')
        label = 'repeat' if repeat else 'first'
        report[label] = dict(results=table, criteria=criteria(table), fields=fields)
    require(identity(root) == proof, 'Changed inputs during analysis')
    store(out/'summary.json', packed(dict(method=proof, **report, scores_equal=pairs[0][0]==pairs[1][0],
                                         rules_equal=pairs[0][1]==pairs[1][1])))
    print('Development comparisons stored. Independent and technical checks remain.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    run(cli.parse_args().root)
