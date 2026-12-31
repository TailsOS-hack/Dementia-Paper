"""WHV-L16. Check training exposure and cell updates by direct scalar arithmetic."""
from __future__ import annotations

import argparse
from math import exp, fsum, isfinite, log1p
from pathlib import Path

import numpy as np
import torch

from cortex.study import group_train as train
from cortex.study.brainlat_release import packed, sha, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def close(a, b):
    require(np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=2e-12, atol=2e-12),
            'Disagreement in adaptive update')


def risk(z, y):
    signed = z if y == 0 else -z
    return max(signed, 0.) + log1p(exp(-abs(signed)))


def trajectory(report, labels, centers, baseline):
    keys = [(c, j) for c in ('Besga', 'COB', 'CLB') if c in centers for j in (0, 1)]
    members = [[i for i, a in enumerate(zip(centers, labels, strict=True)) if a == k]
               for k in keys]
    require(all(members) and sum(map(len, members)) == len(labels) == len(baseline) and
            all(isfinite(w) and w > 0 for w in baseline), 'Unexpected training groups')
    mass = [fsum(baseline[i] for i in group) for group in members]
    p = [m/fsum(mass) for m in mass]
    close(report['p'], p)
    u = [0.]*len(keys)
    rng = np.random.Generator(np.random.PCG64(report['seed'] + 1009*report['mask']))
    min_ratio, max_ratio, min_effective = 1., 1., len(labels)
    require(len(report['trace']) == len(report['history']) > 0, 'Missing adaptive epoch')
    for epoch, (obs, history) in enumerate(zip(report['trace'], report['history'], strict=True), 1):
        order = rng.permutation(len(labels)).tolist()
        require(sha(packed(order)) == obs['order'] and history[0] == epoch, 'Incorrect training order')
        close(u, obs['before'])
        values = obs['logits']
        require(len(values) == len(labels) and all(isfinite(z) for z in values) and
                sum(int(z >= 0) == int(y) for z, y in zip(values, labels, strict=True)) == history[2],
                'Training predictions disagree with correct count')
        zmax = max(u)
        relative = [s*exp(t-zmax) for s, t in zip(p, u, strict=True)]
        q = [a/fsum(relative) for a in relative]
        close(obs['q'], q)
        weights = [0.]*len(labels)
        losses = []
        for j, ids in enumerate(members):
            ratio = .5*(1.+q[j]/p[j])
            require(.5 <= ratio <= .5+.5/p[j]+1.e-12, 'Unbounded change of mass')
            min_ratio, max_ratio = min(min_ratio, ratio), max(max_ratio, ratio)
            for i in ids:
                weights[i] = baseline[i]*ratio
            losses.append(fsum(baseline[i]*risk(values[i], labels[i]) for i in ids)/mass[j])
        close(fsum(weights), fsum(baseline))
        close(obs['risk'], losses)
        w = np.asarray(weights, dtype=np.float32)
        require(obs['weights'] == sha(w.tobytes()), 'Float32 sample weights changed')
        effective = fsum(weights)**2/fsum(v*v for v in weights)
        close(obs['effective'], effective)
        min_effective = min(effective, min_effective)
        center = fsum(a*b for a, b in zip(p, losses, strict=True))
        u = [.8*u[k]+.4*(losses[k]-center) for k in range(len(keys))]
        close(u, obs['after'])
    return dict(epochs=len(report['trace']), exposures=len(labels)*len(report['trace']),
                minimum=min_ratio, maximum=max_ratio, effective=min_effective)


def verify(root, records, repeat):
    out = train.folder(root, repeat)
    proof = train.check(root, out, records)
    require(proof == read(out/'complete.json'), 'Training completion changed')
    stats = []
    for mask, kind, seed in train.keys():
        key = train.base.name(mask, kind, seed)
        row = read(out/(key+'.json'))
        ids, y, b = train.base.subset(records, mask, kind)
        sources = [records[i]['origin']['center'] for i in ids]
        values = trajectory(row, y.tolist(), sources, b.tolist())
        stats.append(dict(key=key, **values))
        require(values['epochs'] == 36, 'Incomplete training')
    for mask in train.sampling.SPLITS:
        for kind in train.ARMS:
            members = train.original.members(out, proof, mask, kind)
            train.original.check_scaling(members, records, mask, kind)
    receipt = dict(verified=stats, audit=digest(Path(__file__)), source=digest(out/'complete.json'))
    store(out/'history-check.json', packed(receipt))
    print('Independent checks of', len(stats), 'fits and',
          sum(v['exposures'] for v in stats), 'training exposures')


def compare(root, records):
    proof = []
    for repeat in (False, True):
        verify(root, records, repeat)
        proof.append(read(train.folder(root, repeat)/'complete.json'))
    rows = []
    for key in train.keys():
        name = train.base.name(*key)
        states, histories = [], []
        for flag, p in enumerate(proof):
            d = train.folder(root, bool(flag))
            states.append(train.base.load(d/name, key[1], p['fits'][name]).state_dict())
            histories.append(read(d/(name+'.json')))
        x, y = states
        require(x.keys() == y.keys(), 'Missing network tensors')
        diff = max(float(torch.max(torch.abs(x[k]-y[k])).item()) for k in x)
        a, b = histories
        rows.append(dict(key=name, state_equal=all(torch.equal(x[k], y[k]) for k in x),
                         trace_equal=a['trace']==b['trace'], history_equal=a['history']==b['history'],
                         max_weight_difference=diff))
    doc = dict(audit=digest(Path(__file__)), results=rows,
               input=[digest(train.folder(root,r)/'history-check.json') for r in (False, True)])
    store(train.folder(root, False)/'repeated.json', packed(doc))
    print('Repeated models with identical weights', sum(r['state_equal'] for r in rows),
          'of', len(rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('mode', choices=('first','second','compare'))
    args = cli.parse_args()
    torch.set_num_threads(2)
    data = train.prep.validate(args.root, verify=False)
    if args.mode == 'compare':
        compare(args.root, data)
    else:
        verify(args.root, data, args.mode == 'second')
