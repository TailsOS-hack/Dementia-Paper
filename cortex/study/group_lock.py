"""WHV-L16. Bind held-out predictions and the unmodified calibration procedure."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex import inference, networks
from cortex.study import (center_lock as base, center_sampling as sampling,
                          group_history as trace, group_train as train)
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


ADAPT = ('AdaptiveE', 'AdaptiveV')
CONTROL = ('E', 'V')
ALL = (*ADAPT, *CONTROL)


def inputs(root, repeat):
    out = train.folder(root, repeat)
    before = root/('center-training-repeat' if repeat else 'center-training')
    lock, previous, rows, prior = base.verify(root, before)
    proof = train.check(root, out, rows)
    require(read(out/'complete.json') == proof, 'Incomplete training set')
    verified = read(out/'history-check.json')
    require(verified['audit'] == digest(Path(trace.__file__)) and
            verified['source'] == digest(out/'complete.json') and
            [q['key'] for q in verified['verified']] == [train.base.name(*z) for z in train.keys()],
            'Incomplete independent training check')
    identity = dict(study='WHV-L16', baseline=digest(before/'lock.json'),
                    training=digest(out/'complete.json'), history=digest(out/'history-check.json'),
                    source=digest(Path(__file__)), libraries={m.__name__:digest(Path(m.__file__))
                        for m in (train, trace, base, networks, inference, sampling)})
    return out, before, identity, rows, prior, proof, previous, lock


def load(out, before, rows, proof, previous, mask):
    predictors = {}
    for name in ALL:
        kind = name[-1]
        directory, stamp = (out, proof) if name in ADAPT else (before, previous)
        models = base.members(directory, stamp, mask, kind)
        base.check_scaling(models, rows, mask, kind)
        predictors[name] = models
    for kind in CONTROL:
        for x, y in zip(predictors[kind], predictors['Adaptive'+kind], strict=True):
            require(torch.equal(x.centre, y.centre) and torch.equal(x.spread, y.spread),
                    'Training folds have different scale parameters')
    return predictors


def assignments(rows, raw, prior):
    require(len(raw) == len(rows) == len(prior), 'Missing out-of-group result')
    for i, (r, z, fixed) in enumerate(zip(rows, raw, prior, strict=True)):
        b = sampling.group_key(r['origin']['center'])
        keys = {str(m) for m in sampling.SPLITS if not m & b}
        require(i == r['i'] and set(z) == keys == set(fixed) and len(keys) == 3,
                'Prediction from ineligible training group')
        for k, cell in z.items():
            require(set(cell) == (set(ALL) if r['accepted'] else set()),
                    'Altered group membership or missing an arm')
            for name, seeds in cell.items():
                require(len(seeds) == 3 and all(type(v) is float for v in seeds) and
                        np.isfinite(seeds).all() and
                        (name not in CONTROL or seeds == fixed[k][name]),
                        'Unmatched reference or invalid network outputs')


def rules(rows, raw, prior, old):
    assignments(rows, raw, prior)
    result = {}
    for mask in base.CALIBRATE:
        pairs = base.composition(rows, mask)
        y = [rows[i]['origin']['y'] for i, m in pairs]
        models = {}
        reference = old['calibrations'][str(mask)]
        require(pairs == reference['source'], 'Different source assignment')
        for name in ALL:
            z = [raw[i][str(m)].get(name) for i, m in pairs]
            spec = base.calibrate(y, z)
            if name in CONTROL:
                require(spec == reference['models'][name], 'Control calibration drift')
            models[name] = spec
        result[str(mask)] = dict(mask=mask, source=pairs, models=models)
    return result


@torch.no_grad()
def replay(out, before, rows, proof, previous):
    models = {m: load(out, before, rows, proof, previous, m) for m in sampling.SPLITS}
    root = out.parent
    results = []
    for i, r in enumerate(rows):
        bit = sampling.group_key(r['origin']['center'])
        x = train.base.tensor(root, r) if r['accepted'] else None
        item = {}
        for mask, members in models.items():
            if not bit & mask:
                item[str(mask)] = {k: base.predict(v, x, k[-1]) for k, v in members.items()
                                   if x is not None}
        results.append(item)
        if (i+1) % 30 == 0:
            print('L16 · out-of-group replay', i+1, 'of', len(rows), flush=True)
    return results


def seal(root, repeat):
    torch.set_num_threads(2)
    out, before, method, rows, prior, proof, previous, old = inputs(root, repeat)
    raw = replay(out, before, rows, proof, previous)
    cuts = rules(rows, raw, prior, old)
    require(inputs(root, repeat)[2] == method, 'Modified training evidence during replay')
    store(out/'omitted.json', packed(raw))
    lock = dict(method=method, outputs=digest(out/'omitted.json'), calibrations=cuts)
    store(out/'lock.json', packed(lock))
    stamp = (digest(out/'lock.json')+'\n').encode('ascii')
    store(out/'lock.sha256', stamp)
    store(root/(out.name+'-selection.sha256'), stamp)
    print('Replay and calibration fixed. No performance comparison run.')


def verify(root, repeat):
    out, before, method, rows, prior, proof, previous, old = inputs(root, repeat)
    for p in (out/'omitted.json', out/'lock.json', out/'lock.sha256',
              root/(out.name+'-selection.sha256')):
        require(not p.is_symlink(), 'Linked calibration or score')
    require((root/(out.name+'-selection.sha256')).read_text().strip() ==
            (out/'lock.sha256').read_text().strip() == digest(out/'lock.json'),
            'Unsealed adaptive outputs')
    raw = read(out/'omitted.json')
    doc = read(out/'lock.json')
    require(doc['outputs'] == digest(out/'omitted.json') and doc['method'] == method and
            doc['calibrations'] == rules(rows, raw, prior, old), 'Changed rules or predictions')
    return rows, raw, doc['calibrations'], proof, previous


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--repeat', action='store_true')
    a = cli.parse_args()
    seal(a.root, a.repeat)
