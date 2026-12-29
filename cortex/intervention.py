"""WHV-E3, matched changes in a displayed map. No refit or disease localization.

Use copies of the fixed ten-channel input. A check has no authority to change
a score, label, reference map or an intake decision. The public example and
the viewer receive only *changes*, never the scores of modified inputs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

from cortex.geometry import check

SIDE = 4
FRACTION = .10
FLOOR = 1.e-12
SEED = 730013
GROUPS = ('signal', 'anatomy')
CONDITIONS = (*GROUPS, 'joint')
REFERENCES = ('original', 'foreground', 'tissue')


class Insufficient(ValueError):
    """Only short fixed reason codes can be displayed by the client."""


def block_totals(a):
    z, y, x = a.shape[-3:]
    check(all(n >= SIDE and not n % SIDE for n in (z, y, x)), 'Bad block grid.')
    blocks = a.reshape(*a.shape[:-3], z//SIDE, SIDE, y//SIDE, SIDE, x//SIDE, SIDE)
    return blocks.sum(axis=(-5, -3, -1))


def expand(shape, ids):
    dims = tuple(n//SIDE for n in shape)
    check(all(n > 0 and n % SIDE == 0 for n in shape) and len(dims) == 3 and
          ids.ndim == 1 and ids.dtype.kind in 'iu' and len(ids) > 0 and
          len(np.unique(ids)) == len(ids) and ids.min() >= 0 and ids.max() < np.prod(dims),
          'Bad block selection.')
    chosen = np.zeros(dims, dtype=bool)
    chosen.ravel()[ids] = True
    for axis in range(3):
        chosen = chosen.repeat(SIDE, axis=axis)
    return chosen


@dataclass(frozen=True)
class Selection:
    sets: tuple
    fractions: list
    mismatch: list
    occupancy: list


def choose(x, support):
    """Same design as the earlier study blocks, with a fixed stream per map."""
    check(x.ndim == 4 and x.shape[0] == 10 and x.shape[1:] == support.shape and
          x.dtype == np.float32 and np.isfinite(x).all() and np.isfinite(support).all()
          and x[1:].min() >= 0, 'Incompatible block inputs.')
    # Use the same foreground as the visible map in scene.display_mask.
    active = x[1] > np.finfo(np.float32).eps
    positive = np.maximum(support, 0.)
    if not active.any() or np.ptp(positive[active]) <= FLOOR:
        raise Insufficient('support')
    mass = block_totals(x[1]).ravel().astype('d')
    pool = np.flatnonzero(mass > 0.)
    weights = block_totals(positive*x[1]).ravel()/np.maximum(mass, 1.e-20)
    order = pool[np.argsort(-weights[pool], kind='stable')]
    total = mass.sum()
    k = int(np.argmin(np.abs(np.cumsum(mass[order])/total - FRACTION))) + 1
    focus = order[:k]
    if k > len(pool)//2 or weights[focus[-1]] <= FLOOR:
        raise Insufficient('support')

    rest = np.maximum(x[1]-x[2:].sum(axis=0), 0.)
    channels = np.concatenate((x[2:], rest[None]), axis=0)
    major = block_totals(channels).argmax(axis=0).ravel()
    options = np.setdiff1d(pool, focus)
    other = major[focus, None] != major[options]
    change = np.abs(mass[focus, None]-mass[options])/SIDE**3
    base_cost = 10.*other + change
    ranking = np.argsort(np.argsort(weights[options], kind='stable'), kind='stable')
    rng = np.random.Generator(np.random.PCG64(SEED))
    sets, mismatch, occupancy = [focus], [], []
    for j in range(5):
        priority = ranking[None, :]/len(options) if j == 0 else rng.random(base_cost.shape)
        target, match = linear_sum_assignment(base_cost + .25*priority)
        check(np.array_equal(target, np.arange(k)) and len(np.unique(match)) == k,
              'Incomplete matched assignment.')
        sets.append(options[match])
        mismatch.append(float(other[target, match].mean()))
        occupancy.append(float(change[target, match].mean()))
    fractions = [float(mass[ids].sum()/total) for ids in sets]
    return Selection(tuple(sets), fractions, mismatch, occupancy)


def amounts(d):
    """L1 distance on the normalized signal and the nine remaining inputs."""
    a = np.abs(d)
    return np.array([a[0].sum(dtype='d'), a[1:].sum(dtype='d')])


def changes(x, blurred, selection):
    """Set one common target amount per group across all six masks."""
    check(x.dtype == np.float32 and blurred.shape == x.shape and
          np.isfinite(blurred).all() and len(selection.sets) == 6, 'Invalid blur.')
    items, sizes = [], []
    for ids in selection.sets:
        mask = expand(x.shape[1:], ids)
        src = x[:, mask].astype('d')
        delta = blurred[:, mask].astype('d') - src
        items.append((mask, src, delta))
        sizes.append(amounts(delta))
    sizes = np.stack(sizes)
    if np.any(sizes <= 0) or not np.isfinite(sizes).all():
        raise Insufficient('amount')
    requested = sizes.min(axis=0)
    factors = requested / sizes
    patches = []
    errors = []
    for (mask, src, delta), scale in zip(items, factors, strict=True):
        edited = src.copy()
        edited[0] += delta[0]*scale[0]
        edited[1:] += delta[1:]*scale[1]
        edited = edited.astype('f')
        actual = amounts(edited.astype('d')-src)
        if not (np.isfinite(edited).all() and np.all(actual > 0)
                and np.allclose(actual, requested, rtol=.0001, atol=.000001)):
            raise Insufficient('amount')
        errors.append(np.abs(actual-requested))
        patches.append((mask, edited))
    info = dict(amounts=requested.tolist(), factors=factors.tolist(),
                error=np.max(errors, axis=0).tolist())
    return patches, info


def score_changes(net, x, patches, base, called_ad):
    """Evaluate one copy at a time with the ensemble in its original precision."""
    sign = 1. if called_ad else -1.
    check(len(patches) == 6 and np.isfinite(base) and 0 <= base <= 1, 'Invalid baseline.')
    rows = {name: [] for name in CONDITIONS}
    for mask, edited in patches:
        for name in CONDITIONS:
            altered = x.copy()
            if name != 'anatomy':
                altered[0, mask] = edited[0]
            if name != 'signal':
                altered[1:, mask] = edited[1:]
            p, _ = net.predict(altered)
            check(p.shape == (1,) and np.isfinite(p).all() and 0 <= p[0] <= 1,
                  'Invalid score for a modified copy.')
            rows[name].append(sign*(base-float(p[0])))
    return rows


def measures(drops):
    """Six signed drops in the order highlight, low, then four matched alternatives."""
    v = np.asarray(drops, dtype='d')
    check(v.shape == (6,) and np.isfinite(v).all() and (np.abs(v) <= 1.).all(),
          'Invalid comparison drops.')
    random = float(v[2:].mean())
    return dict(drops=v.tolist(), mean=random, extra=float(v[0])-random,
                absolute=float(abs(v[0])-np.abs(v[2:]).mean()))


def single(net, x, blurred, explanation, support):
    try:
        groups = choose(x, support)
        patches, size = changes(x, blurred, groups)
    except Insufficient as err:
        return dict(unavailable=str(err))
    drops = score_changes(net, x, patches, explanation.probability, explanation.called_ad)
    interactions = (np.array(drops['joint'])-drops['signal']-drops['anatomy']).tolist()
    return dict(sets=[ids.tolist() for ids in groups.sets], fractions=groups.fractions,
                tissue=groups.mismatch, occupancy=groups.occupancy, **size,
                effects={k: measures(v) for k, v in drops.items()}, residual=interactions)


def verify_original(net, x, explanation):
    check(net.arm == 'E' and len(net.models) == 3 and all(not m.training for m in net.models)
          and x.shape == (10, 64, 64, 64) and x.dtype == np.float32 and
          tuple(explanation.layer) == (16, 16, 16), 'Wrong reference for the experiment.')
    p, members = net.predict(x)
    check(np.array_equal(members[0], explanation.raw) and len(members[0]) == 3 and
          float(p[0]) == explanation.probability and explanation.threshold == net.threshold and
          bool(p[0].item() >= net.threshold) == explanation.called_ad, 'Prediction changed.')


def evaluate(net, x, explanation, fields):
    """Accept signed AD fields only. Project the original prediction target once."""
    verify_original(net, x, explanation)
    replay = net.explain(x)
    check(np.array_equal(replay.signed, explanation.signed) and
          np.array_equal(replay.components, explanation.components), 'Original field changed.')
    check(set(fields) <= set(REFERENCES) and 'original' in fields and
          np.array_equal(fields['original'], explanation.signed), 'Unexpected map selection.')
    result = {}
    blurred = gaussian_filter(x, sigma=(0, 1.5, 1.5, 1.5), mode='constant', cval=0., truncate=4.)
    for name, field in fields.items():
        sign = 1. if explanation.called_ad else -1.
        result[name] = single(net, x, blurred, explanation, sign*field)
    verify_original(net, x, explanation)
    return result


def block_frame(projector, display_frame):
    """Display voxel center to continuous block coordinates, starting at the low edge."""
    check(tuple(projector.target) == (64, 64, 64), 'Unexpected input grid.')
    matrix = np.linalg.solve(projector.grid, display_frame)
    matrix[:3, 3] += .5
    matrix[:3, :] /= SIDE
    check(np.isfinite(matrix).all() and np.allclose(matrix[3], (0., 0., 0., 1.)) and
          np.allclose(matrix[:3, :3], np.diag(matrix.diagonal()[:3]), atol=1.e-9) and
          np.all(matrix.diagonal()[:3] > 0.), 'Unregistered experiment grid.')
    return matrix


def study(net, x, explanation, comparison, projector, display_frame):
    """Only test maps the viewer can display. Caller isolates all failures."""
    from cortex.map_comparison import compare
    fields = dict(original=explanation.signed)
    if comparison and comparison.get('views'):
        _, options = compare(net, x, explanation)
        for meta, _, _ in comparison['views']:
            key = meta['key']
            check(key in options and key not in fields, 'Unknown map reference.')
            fields[key] = options[key]
    frame = block_frame(projector, display_frame)
    return dict(version='WHV-E3', frame=frame.tolist(), views=evaluate(net, x, explanation, fields))
