"""WHV-L17. Bind the revised out-of-group scores and calibration to both refits."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_lock as base, center_sampling as design, reconciled_train as fit,
                          reconciled_history as history)
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


ADAPT = ('AdaptiveE','AdaptiveV')
NEURAL = (*fit.base.nets.ARMS, *ADAPT)
ALL = (*NEURAL,'J')
PLAN = fit.DOC.with_name('reconciled-evaluation.md')


def identity(root):
    return dict(plan=digest(PLAN), training=digest(root/fit.OUT/'repeated.json'),
                revision=fit.q.signature(root), code=digest(Path(__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                (fit, history, base, design, base.networks, base.numeric, base.stats)})


def predictors(directory, rows, proof, mask, kinds=NEURAL):
    out = {}
    for name in kinds:
        require(name in NEURAL and name not in out, 'Unsupported refit')
        kind = name[-1]
        family = fit.ADAPT if name in ADAPT else fit.FIXED
        networks = base.members(directory/family, proof['models'][family], mask, kind)
        base.check_scaling(networks, rows, mask, kind)
        out[name] = networks
    return out


def assignments(rows, raw):
    require(len(raw) == len(rows), 'Missing revised scores')
    for i, (v, z) in enumerate(zip(rows, raw, strict=True)):
        bit = design.group_key(v['origin']['center'])
        require(i == v['i'] and set(z) == {str(m) for m in design.SPLITS if not m & bit}
                and len(z) == 3, 'Held-out assignment changed')
        for scores in z.values():
            require(set(scores) == (set(ALL) if v['accepted'] else set()),
                    'Incorrect handling of a failed case')
            for name, values in scores.items():
                require(np.shape(values) == ((1,) if name == 'J' else (3,)) and
                        np.isfinite(values).all() and all(type(v) is float for v in values),
                        'Unknown score shape or type')


def rules(rows, raw):
    assignments(rows, raw)
    result = {}
    for m in base.CALIBRATE:
        pairs = base.composition(rows, m)
        labels = [rows[i]['origin']['y'] for i, _ in pairs]
        available = sum(rows[i]['accepted'] for i, _ in pairs)
        methods = {}
        for name in ALL:
            series = [raw[i][str(k)].get(name) for i, k in pairs]
            spec = base.calibrate(labels, series)
            require(spec['n'] == len(pairs) and spec['available'] == available,
                    'Provenance of calibration scores changed')
            methods[name] = spec
        result[str(m)] = dict(source=pairs, mask=m, models=methods)
    return result


@torch.no_grad()
def replay(root, rows, proof, repeat):
    directory = fit.folder(root, repeat)
    regional = read(directory/'regional.json')
    models = {m:predictors(directory,rows,proof,m) for m in range(1,7)}
    output = []
    for i, row in enumerate(rows):
        bit = design.group_key(row['origin']['center'])
        x = fit.base.tensor(root,row) if row['accepted'] else None
        scores = {}
        for m in models:
            if bit & m:
                continue
            info = {}
            if x is not None:
                info = {name:base.predict(networks,x,name[-1]) for name,networks in models[m].items()}
                contrast = regional[str(m)]
                require(i not in contrast['indices'], 'Regional model overlap')
                features = design.shape_terms([row['ratios']])
                info['J'] = [float(design.logits(features, contrast['model'])[0])]
            scores[str(m)] = info
        output.append(scores)
        if (i+1)%35 == 0:
            print('L17 · omitted scores',i+1,'of',len(rows),flush=True)
    return output


def seal(root, repeat):
    torch.set_num_threads(2)
    rows = fit.q.records(root)
    proof = history.validated(root,rows)[int(repeat)]
    directory = fit.folder(root,repeat)
    stamp = identity(root)
    raw = replay(root, rows, proof, repeat)
    cuts = rules(rows,raw)
    require(stamp == identity(root) and fit.validated(root, rows, repeat) == proof,
            'Training changed during replay')
    store(directory/'omitted.json',packed(raw))
    lock = dict(method=stamp, fit=digest(directory/'complete.json'), outputs=digest(directory/'omitted.json'),
                calibrations=cuts)
    store(directory/'lock.json',packed(lock))
    store(root/fit.OUT/(directory.name+'.sha256'),(digest(directory/'lock.json')+'\n').encode('ascii'))
    print('L17 · rules and out-of-group scores locked. No threshold selected on outcomes.')


def verify(root):
    rows = fit.q.records(root)
    proofs = history.validated(root,rows)
    inputs = []
    for repeat in (False, True):
        d = fit.folder(root, repeat)
        f = root/fit.OUT/(d.name+'.sha256')
        require(not any(z.is_symlink() for z in (d/'lock.json',d/'omitted.json',f)) and
                f.read_text().strip() == digest(d/'lock.json'), 'Unsealed assessment')
        doc = read(d/'lock.json')
        raw = read(d/'omitted.json')
        require(doc['method'] == identity(root) and doc['outputs'] == digest(d/'omitted.json') and
                doc['fit'] == digest(d/'complete.json') and rules(rows,raw) == doc['calibrations'],
                'Changed refit outputs')
        inputs.append((raw,doc['calibrations']))
    require(inputs[0] == inputs[1], 'Revised outputs disagree across refits')
    return rows, *inputs[0], proofs


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--repeat', action='store_true')
    args = cli.parse_args()
    seal(args.root, args.repeat)
