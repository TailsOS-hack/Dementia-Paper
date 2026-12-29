"""Verify WHV-E3 in the private pilot directory.

Rebuild the block selections with the earlier study code. Recompute the edits
and all single-volume scores using one-dimensional filters and the raw weights.
Rebuild summary metrics and resample participant positions, including reversals.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from cortex.study import (attribution as original, intervention_study as study,
                          reference_fields as references, weak_verify as functional)
from cortex.study.cache import write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

VIEWS = ('original', 'foreground', 'tissue')
KINDS = ('signal', 'anatomy', 'joint')


def close(a, b, error='Numerical discrepancy', *, tol=1.e-12):
    x, y = np.asarray(a, dtype='d'), np.asarray(b, dtype='d')
    require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
            and np.allclose(x, y, atol=tol, rtol=tol), error)


def filter_axes(x):
    temp = x.copy()
    for axis in (1, 2, 3):
        temp = gaussian_filter1d(temp, 1.5, axis=axis, mode='constant', cval=0., radius=6)
    return temp


def distance(delta):
    values = np.abs(delta)
    individual = values.sum(axis=1, dtype=np.float64)
    return np.array([individual[0], math.fsum(individual[1:])])


def match(x, support):
    domain = x[1] > np.finfo('f').eps
    positive = np.maximum(support[domain], 0.)
    if (not positive.size or np.ptp(positive)<1.e-12 or not np.any(positive>0.) or
            np.quantile(positive[positive>0.], .995)<=1.e-12):
        return 'map', None, None
    block = original.Blocks(x, support)
    focus = block.highest(.10)
    if np.ptp(positive)<=1.e-12 or focus is None:
        return 'support', None, None
    rng = np.random.default_rng(730013)
    picked = [block.control(focus, rng, i==0) for i in range(5)]
    indices = [focus]+[p[0] for p in picked]
    masks = [block.mask(i) for i in indices]
    for m in masks[1:]:
        require(not (m & masks[0]).any() and int(m.sum())==64*len(focus),
                'Overlapping or incomplete control')
    return None, masks, dict(sets=[i.tolist() for i in indices],
                             fractions=[block.fraction(i) for i in indices],
                             tissue=[p[1]['tissue_mismatch'] for p in picked],
                             occupancy=[p[1]['occupancy_mismatch'] for p in picked])


def equalize(x, blurred, masks):
    errors = []
    deltas = [blurred[:, m].astype('d')-x[:, m] for m in masks]
    raw = np.array([distance(z) for z in deltas])
    size = raw.min(0)
    if (size<=0).any():
        return None
    scales = size/raw
    values = []
    for mask, d, factors in zip(masks, deltas, scales, strict=True):
        full = x.copy()
        values_in = x[:, mask]
        scaled = d*factors[[0]+[1]*9, None]
        full[:, mask] = values_in+scaled
        actual = distance(full[:, mask].astype('d')-values_in)
        if (actual<=0).any() or np.any(np.abs(actual-size)>.000001+.0001*size):
            return None
        errors.append(np.abs(size-actual))
        require(np.array_equal(full[:, ~mask], x[:, ~mask]), 'Leak outside the requested mask')
        values.append(full)
    return values, size, scales, np.max(errors, axis=0)


@torch.no_grad()
def direct(x, states, cal):
    t = torch.as_tensor(x)[None]
    logits = torch.stack([functional.head(t, s) for s in states])
    p = torch.sigmoid(logits.mean(0)*cal['slope']+cal['offset']).item()
    return float(p), logits[:, 0].tolist()


def replay(x, blurred, signed, record, score, target, states, cal, original_ok):
    why, masks, computed = match(x, signed if target else -signed)
    if not original_ok:
        why = 'map'
    if why is not None:
        require(record==dict(unavailable=why), 'Incorrect field availability')
        return 0, 0.
    patches = equalize(x, blurred, masks)
    if not patches:
        require(record==dict(unavailable='amount'), 'Incorrect change availability')
        return 0, 0.
    edits, sizes, factors, errors = patches
    require(all(record[k]==v for k,v in computed.items()), 'Matched masks or tissue changed')
    for k, expected in [('amounts', sizes), ('factors', factors), ('error', errors)]:
        close(record[k], expected, 'Wrong amount or change ratio', tol=1.e-9)
    require(np.max(factors)<=1 and np.min(factors)>0, 'Change amplification')
    residual = np.zeros(6)
    maximum = 0.
    for k in KINDS:
        drops = []
        for edited in edits:
            a = edited.copy()
            if k=='signal':
                a[1:] = x[1:]
            if k=='anatomy':
                a[0] = x[0]
            v, _ = direct(a, states, cal)
            drops.append(score-v if target else v-score)
        actual = record['effects'][k]
        delta = max(abs(p-q) for p,q in zip(drops, actual['drops'], strict=True))
        maximum = max(delta, maximum)
        require(delta<=1.e-6, 'Direct forward calculation failed')
        v = actual['drops']
        residual += np.array(v)*(1 if k=='joint' else -1)
        average = math.fsum(v[2:])/4
        close([actual['mean'], actual['extra'], actual['absolute']],
              [average, v[0]-average, abs(v[0])-math.fsum(map(abs, v[2:]))/4])
    close(record['residual'], residual)
    return 18, maximum


def metrics(v):
    rates = v['fractions']
    parts = v['factors'][0]
    balance = dict(focus=rates[0], low=rates[1], control=np.mean(rates[2:]),
                   blocks=len(v['sets'][0]), low_mismatch=v['tissue'][0],
                   mismatch=np.mean(v['tissue'][1:]), low_occupancy=v['occupancy'][0],
                   occupancy=np.mean(v['occupancy'][1:]), signal=v['amounts'][0],
                   anatomy=v['amounts'][1], high_signal=parts[0], high_anatomy=parts[1],
                   residual=v['residual'][0], residual_control=np.mean(v['residual'][2:]),
                   residual_extra=v['residual'][0]-np.mean(v['residual'][2:]))
    measurements = {}
    for k in KINDS:
        high, low, *others = v['effects'][k]['drops']
        avg = np.mean(others)
        mean_abs = np.mean(np.abs(others))
        measurements[k] = dict(high=high, low=low, control=avg, extra=high-avg,
                               absolute=abs(high)-mean_abs, absolute_high=abs(high),
                               absolute_control=mean_abs, lowest=min(others), highest=max(others),
                               high_minus_low=high-low)
    return balance, measurements


def check_statistics(rows, result):
    if not rows:
        require(result=={}, 'Estimates from no observations')
        return 0
    n = len(rows)
    require(all(set(row)==set(result) for row in rows), 'Missing endpoints')
    index = np.random.Generator(np.random.PCG64(390803)).integers(0, n, (10000, n))
    for name, summary in result.items():
        sample = np.array([row[name] for row in rows])
        close(summary['mean'], math.fsum(sample)/n)
        close(summary['median'], np.median(sample))
        if n>1:
            sims = sample[index].sum(axis=1)/n
            close(summary['ci'], np.percentile(sims, [2.5, 97.5]))
        else:
            require(summary['ci'] is None, 'Interval for one observation')
    return len(result)


def group(rows, actual):
    complete = [metrics(r) for r in rows if 'unavailable' not in r]
    missing = Counter(r['unavailable'] for r in rows if 'unavailable' in r)
    require(actual['attempts']==len(rows) and actual['missing']==missing and
            actual['available']==len(complete) and actual['edits']==18*len(complete),
            'Wrong group counts')
    num = check_statistics([x for x, _ in complete], actual['balance'])
    for k in KINDS:
        items = [effects[k] for _, effects in complete]
        changes = actual['changes'][k]
        require(changes['larger']==sum(r['extra']>0 for r in items) and
                changes['same']==sum(r['extra']==0 for r in items) and
                changes['rise']==sum(r['high']<0 for r in items) and
                changes['decline']==sum(r['high']>0 for r in items),
                'Wrong direction of change')
        num += check_statistics(items, changes['estimates'])
    return num


def check(root):
    folder = root/study.FOLDER
    path = folder/'summary.json'
    stamp = digest(path)
    doc = read(path)
    method, rows, net, prior = study.setup(root)
    require(doc['method']==method==read(folder/'method.json') and
            method['draws']==10000 and method['selection']==730013 and
            method['bootstrap']==390803, 'Wrong plan or inputs')
    states = [m.state_dict() for m in net.models]
    settings = method['calibration']
    tested = checked = pos = 0
    field_error = edit_error = 0.
    splits = {k:[] for k in ('train','val')}
    sources = {}
    for i, row in enumerate(rows):
        split = row['split']
        fp = folder/f'{i:02}.json'
        require(not fp.is_symlink(), 'Wrong receipt type')
        sources[fp.name] = digest(fp)
        rec = read(fp)
        item = rec['data']
        require(rec['key']==dict(index=i, split=split, tensor=row['tensor'], method=study.checksum(method))
                and rec['digest']==study.checksum(item) and split==item['split'] and
                set(item['views'])==set(item['fields'])==set(VIEWS), 'Invalid receipt')
        x = study.tensor(root, i, row)
        expl = study.original(net, x, root, prior, pos if split=='val' else None)
        pos += int(split=='val')
        predicted, raw = direct(x, states, settings)
        called = predicted>=settings['threshold']
        require(item['input']==study.hashed(x) and predicted==expl.probability==item['probability']
                and raw==item['raw']==expl.raw and called==item['target']==expl.called_ad,
                'Base prediction or tissue tensor changed')
        signed = study.fields(net, x, expl)
        modes, _, decision = references.calculate(x, net, predicted, expl.signed)
        require(decision==called, 'Direction changed')
        blurred = filter_axes(x)
        original_ok = expl.display(x[1]>np.finfo('f').eps) is not None
        for k in VIEWS:
            require(study.hashed(signed[k])==item['fields'][k], 'Field changed')
            diff = float(abs(modes[k]['field']-signed[k]).max())
            require(diff<=(1.e-6 if k=='original' else 1.e-12), 'Alternative field calculation failed')
            field_error = max(field_error, diff)
            n, err = replay(x, blurred, signed[k], item['views'][k], predicted, called, states,
                            settings, original_ok)
            tested += n
            edit_error = max(edit_error, err)
        splits[split].append(item['views'])
        print('WHV-E3 · checked', i+1, 'of', len(rows), flush=True)
    require(digest(path)==stamp and study.signature(root)==method and
            sources==doc['sources'] and len(splits['train'])==32 and len(splits['val'])==pos==11,
            'Inputs changed during replay')
    for split, subset in splits.items():
        require(set(doc['groups'][split])==set(VIEWS), 'Missing view')
        for k in VIEWS:
            checked += group([q[k] for q in subset], doc['groups'][split][k])
    require(tested==sum(v['edits'] for g in doc['groups'].values() for v in g.values()),
            'Edit denominators changed')
    proof = dict(source=stamp, checker=digest(Path(__file__)), records=len(rows), views=3*len(rows),
                 estimates=checked, draws=10000, edits=tested, discrepancy=edit_error,
                 field_discrepancy=field_error, validation_fields=pos,
                 modules={m.__name__:digest(Path(m.__file__)) for m in (original,references,functional)})
    write_json(folder/'recheck.json', proof)
    print('WHV-E3 · verified', tested, 'edits and', checked, 'summary estimates.')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    check(cli.parse_args().root)
