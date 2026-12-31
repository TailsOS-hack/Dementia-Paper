"""WHV-L17. Two independent retrainings after the complete release comparison."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cortex.study import (center_train as base, center_sampling as sample, center_lock as fixed,
                          group_train as adaptive, group_history as history, quarantine as q)
from cortex.study.brainlat_release import packed, sha, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


OUT = 'reconciled'
FIXED, ADAPT = 'fixed', 'adaptive'
ARMS = {FIXED: base.nets.ARMS, ADAPT: adaptive.ARMS}
N = 126
DOC = q.review.rem.PLAN.with_name('reconciled-training.md')


def folder(root, repeat):
    d = root/OUT/('repeat' if repeat else 'first')
    require(not d.is_symlink() and not d.parent.is_symlink() and
            all(not (d/k).is_symlink() for k in ARMS), 'Linked refit directory')
    return d


def keys():
    plan = [(k, key) for k in ARMS for key in base.keys() if key[1] in ARMS[k]]
    require(len(set(plan)) == len(plan) == N and len(adaptive.keys()) == 42 and
            len(base.nets.SEEDS) == 3 and base.nets.EPOCHS == 36, 'Different refit schedule')
    return plan


def identity(root, rows):
    return dict(study='WHV-L17', review=q.signature(root), cohort=sha(packed(rows)),
                plan=digest(DOC), source=digest(Path(__file__)), fixed=base.method(root,'mps'),
                adaptive=digest(adaptive.PLAN), modules={m.__name__:digest(Path(m.__file__))
                for m in (sample, fixed, q, adaptive, adaptive.policy, history)})


def controls(data):
    return {str(m):sample.fit_control(data.records, data.features, m, 'J') for m in sample.SPLITS}


def check_controls(rows, models):
    require(set(models) == {str(m) for m in sample.SPLITS}, 'Missing regional comparison')
    for m in sample.SPLITS:
        cell = models[str(m)]
        positions = sample.partition(rows, m)
        require(cell['indices'] == positions.tolist() and cell['kind'] == 'J' and cell['mask'] == m,
                'Regional model changed training group')
        fields = sample.shape_terms([rows[i]['ratios'] for i in positions])
        y, c, age = sample.parameters(rows, positions)
        w = sample.weight(y, c, age, True)
        require(sample.fit(fields, y, w, 'J') == cell['model'] and
                cell['effective'] == sample.effective(w), 'Regional model differs on recalculation')


def align(first, second):
    require(all(first[k] == second[k] for k in
                ('kind','seed','mask','device','indices','effective','parameters')) and
            first['history'][0] == second['history'][0] and
            len(second['trace']) == len(first['history']) == len(second['history']),
            'Adaptive and fixed training are not paired')


def attest(directory, rows, family, key):
    name = base.name(*key)
    require(family in ARMS and key[1] in ARMS[family], 'Unexpected network family')
    path = directory/family/name
    proof = base.verify_fit(path, rows, *key, 'mps')
    if family == ADAPT:
        align(read(directory/FIXED/(name+'.json')), read(path.with_suffix('.json')))
    return proof


def complete(root, rows, repeat):
    d = folder(root, repeat)
    require(read(d/'method.json') == identity(root, rows), 'Different release, assignment or training')
    check_controls(rows, read(d/'regional.json'))
    checks = {k:{} for k in ARMS}
    for family, key in keys():
        checks[family][base.name(*key)] = attest(d, rows, family, key)
    for name, group in checks.items():
        entries = {k+ext for k in group for ext in ('.json','.pt')}
        require({p.name for p in (d/name).iterdir()} == entries, 'Unexpected fit checkpoint')
    return dict(method=digest(d/'method.json'), controls=digest(d/'regional.json'),
                models={k:dict(fits=v) for k,v in checks.items()})


def validated(root, rows, repeat):
    value = complete(root, rows, repeat)
    d = folder(root, repeat)
    require(read(d/'complete.json') == value, 'Refit proof changed')
    return value


def train(root, repeat=False):
    torch.set_num_threads(2)
    require(torch.backends.mps.is_available(), 'Use the original accelerator')
    rows = q.records(root)
    if repeat:
        validated(root, rows, False)
    out = folder(root, repeat)
    require(not (out/'complete.json').exists(), 'Use verification for a complete run')
    for k in ARMS:
        private(out/k)
    store(out/'method.json', packed(identity(root, rows)))
    data = base.Data(root, rows)
    store(out/'regional.json', packed(controls(data)))
    for pos, (family, key) in enumerate(keys(), 1):
        f = out/family/base.name(*key)
        require(not any(f.with_suffix(s).is_symlink() for s in ('.json','.pending','.pt','.next')),
                'Linked network checkpoint')
        stamp = f.with_suffix('.json')
        if not stamp.exists():
            fit = base.fit_one if family == FIXED else adaptive.one
            model, results = fit(data, *key, 'mps')
            base.write_fit(f, model, results)
            del model
        attest(out, rows, family, key)
        print('L17 · revised fits',pos,'of',N,'·',round(read(stamp)['seconds'],1),'s',flush=True)
    require(q.records(root) == rows, 'Changed inputs')
    store(out/'complete.json', packed(complete(root,rows,repeat)))
    print('All fixed, adaptive and regional fits recorded. No assessment decisions.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--repeat', action='store_true')
    args = cli.parse_args()
    train(args.root, args.repeat)
