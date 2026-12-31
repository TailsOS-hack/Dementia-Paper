"""WHV-L17. Reconstruct participants, weights and repeated optimizer histories."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from cortex.study import reconciled_train as run
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


BITS = dict(Besga=1, COB=2, CLB=4)


def confirm_roster(old, new, held):
    """Independent eligibility via archive identifiers, never by pooled position."""
    require(len(old) == len(new), 'A planned row was lost')
    lost = set()
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        key = a['origin']
        require(a['i'] == b['i'] == i and key['center'] in BITS, 'Changed study order')
        if key['center'] != 'Besga' and key['index'] in held and a['accepted']:
            require(not b['accepted'] and set(b) == {'i','origin','accepted','stage','failure'} and
                    b['origin'] == {**key, 'issues':['source_conflict']} and
                    b['stage'] == 'intake' and b['failure'] == 'source_conflict',
                    'Unexpected handling of a disputed image')
            lost.add(i)
        else:
            require(a == b, 'Unrelated development record changed')
    return lost


def assignments(root, rows):
    old = read(root/'center-development/index.json')['records']
    inventory = read(root/'release-integrity/index.json')['records']
    signal = Counter(r['pixel'] for r in inventory)
    archive = {r['source'] for r in inventory if signal[r['pixel']] > 1}
    catalog = run.q.review.src.roster(root/'bl-development')
    held = {i for i,r in enumerate(catalog) if r['archive'] in archive}
    blocked = run.q.verified(root)[0]
    selected = {r['origin']['index'] for r in old if r['origin']['center'] != 'Besga'}
    require(len(old) == 281 and len(catalog) == 404 and len(inventory) == 587 and
            len(selected) == 249 and held <= blocked and (blocked-held).isdisjoint(selected),
            'Reconstructed assignment differs on a planned record')
    return old, confirm_roster(old, rows, blocked)


def members(rows, mask):
    require(type(mask) is int and 1 <= mask <= 7, 'Invalid source mask')
    return [i for i,r in enumerate(rows) if r['accepted'] and mask & BITS[r['origin']['center']]]


def check_same(a, b):
    left, x = a
    right, y = b
    require(left.keys() == right.keys() and all(left[k].shape == right[k].shape and
            left[k].dtype == right[k].dtype for k in left), 'Mismatched model structures')
    same = all(torch.equal(left[k], right[k]) for k in left)
    gap = max(float(torch.max(torch.abs(left[k].double()-right[k].double()))) for k in left)
    comparable = lambda item: {k:v for k,v in item.items() if k not in ('seconds','model')}
    return dict(state=same, history=comparable(x) == comparable(y), max_error=gap)


def read_fit(directory, proof, key):
    name = run.base.name(*key)
    m = run.base.load(directory/name, key[1], proof['fits'][name])
    return m.state_dict(), read(directory/(name+'.json'))


def past(root, old, repeat):
    directory = root/('center-training-repeat' if repeat else 'center-training')
    require(read(directory/'lock.json')['method'] == run.fixed.basis(root, directory),
            'Original baseline lock changed')
    base = run.fixed.unchanged(directory, old)
    alt = run.adaptive.folder(root, repeat)
    ref = run.adaptive.check(root, alt, old)
    require(ref == read(alt/'complete.json'), 'Original adaptive fit changed')
    return {run.FIXED:(directory, base), run.ADAPT:(alt, ref)}


def replay(root, rows, repeat):
    d = run.folder(root, repeat)
    proof = run.validated(root, rows, repeat)
    old, lost = assignments(root, rows)
    previous = past(root, old, repeat)
    result, similar = [], []
    for family, key in run.keys():
        mask, kind, _ = key
        name = run.base.name(*key)
        current = read_fit(d/family, proof['models'][family], key)
        entry = current[1]
        ids = members(rows, mask)
        require(entry['indices'] == ids and lost.isdisjoint(ids), 'Refit membership changed')
        if family == run.ADAPT:
            indices, labels, weights = run.base.subset(rows, mask, kind)
            require(indices.tolist() == ids, 'Mismatch in training subset')
            checks = run.history.trajectory(entry, labels.tolist(),
                     [rows[i]['origin']['center'] for i in ids], weights.tolist())
            result.append(dict(key=name, **checks))
        if members(old, mask) == ids:
            prior = read_fit(*previous[family], key)
            similar.append(dict(family=family, key=name, **check_same(prior, current)))
    old_control = read(previous[run.FIXED][0]/'controls.json')
    new_control = read(d/'regional.json')
    for mask in range(1, 8):
        for family, arms in run.ARMS.items():
            for kind in arms:
                group = run.fixed.members(d/family, proof['models'][family], mask, kind)
                run.fixed.check_scaling(group, rows, mask, kind)
        require(new_control[str(mask)]['indices'] == members(rows, mask), 'Regional membership mismatch')
        if members(old, mask) == members(rows, mask):
            require(new_control[str(mask)] == old_control[str(mask)]['J'], 'Unchanged control differs')
    require(len(result) == 42 and len(similar) > 0 and all(s['state'] and s['history'] for s in similar),
            'Refitted models disagree on an unchanged source subset')
    report = dict(source=digest(d/'complete.json'), audit=digest(Path(__file__)),
                  unchanged=similar, adaptive=result, lost=len(lost), checked=len(run.keys()))
    store(d/'history.json', packed(report))
    print('L17 · verified all training groups and',len(similar),'unchanged fits')
    return proof


def compare(root, rows):
    proofs = [replay(root, rows, rep) for rep in (False, True)]
    dirs = [run.folder(root, rep) for rep in (False, True)]
    comparisons = []
    for family, key in run.keys():
        pair = [read_fit(d/family, proof['models'][family], key)
                for d, proof in zip(dirs, proofs, strict=True)]
        comparisons.append(dict(family=family, key=run.base.name(*key), **check_same(*pair)))
    require(proofs[0]['method'] == proofs[1]['method'] and proofs[0]['controls'] == proofs[1]['controls']
            and len(comparisons) == 126 and all(c['history'] and c['state'] for c in comparisons),
            'Repeat training differences require separate review')
    outcome = dict(audit=digest(Path(__file__)), checked=[digest(d/'history.json') for d in dirs],
                   results=comparisons)
    store(root/run.OUT/'repeated.json', packed(outcome))
    print('L17 · all repeated histories, states and controls reproduced.')


def validated(root, rows):
    dirs = [run.folder(root, rep) for rep in (False, True)]
    prior = read(root/run.OUT/'repeated.json')
    require(prior['audit'] == digest(Path(__file__)) and
            prior['checked'] == [digest(d/'history.json') for d in dirs] and
            prior['results'] == [dict(family=k, key=run.base.name(*key), state=True, history=True,
                                      max_error=0.) for k, key in run.keys()],
            'Repeat checks are missing')
    for d in dirs:
        v = read(d/'history.json')
        require(v['source'] == digest(d/'complete.json') and v['audit'] == digest(Path(__file__)),
                'Incomplete history check')
    assignments(root, rows)
    return [run.validated(root, rows, rep) for rep in (False, True)]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('mode', choices=('first','compare'))
    args = cli.parse_args()
    torch.set_num_threads(2)
    population = run.q.records(args.root)
    if args.mode == 'first':
        replay(args.root, population, False)
    else:
        compare(args.root, population)
