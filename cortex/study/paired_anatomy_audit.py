"""WHV-V3. Independent counts and uncertainty audit at the saved transformations."""
from __future__ import annotations

import argparse
from itertools import product
from math import fsum, isclose
from pathlib import Path
import numpy as np
import nibabel as nib
from cortex.study import paired_comparison as study, paired_masks as masks
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

AXES = {'main': [0., 0., 0.], 'S-2': [-2., 0., 0.], 'S+2': [2., 0., 0.],
        'A-2': [0., -2., 0.], 'A+2': [0., 2., 0.],
        'R-2': [0., 0., -2.], 'R+2': [0., 0., 2.]}
ORDER = ('L', 'R')


def same(x, y):
    require(isclose(x, y, abs_tol=1.e-10, rel_tol=1.e-10), 'Numeric discrepancy')


def locate(m, row):
    return np.einsum('ij,...j->...i', m[:3, :3], row) + m[:3, 3]


def volume(frame, coords):
    a, b, c = frame[:3, :3].T
    return abs(float(np.dot(a, np.cross(b, c)))) * len(coords)


def required_voxels(arr, accepted):
    return np.column_stack(np.where(np.isin(arr, list(accepted))))


def load_arrays(src, dest, index, field, expected):
    with np.load(dest / (masks.key(index, field) + '.npz'), allow_pickle=False) as f:
        segmentation = f['mask']
        display = f['frame']
    result = {}
    for side, label in zip(ORDER, (17, 53), strict=True):
        p = src / f'ref-{index:02}-{side}.nii.gz'
        obj = nib.load(p)
        frame = np.eye(4)
        frame[:3, :3] = obj.affine[:3, :3][::-1, ::-1]
        frame[:3, 3] = obj.affine[:3, 3][::-1]
        centers = required_voxels(np.asanyarray(obj.dataobj), (1, 2, 3, 4, 6, 7))[:, ::-1]
        estimate = required_voxels(segmentation, (label,))
        require(len(centers) > 0 and len(estimate) > 0, 'Unexpected empty region')
        reference_volume, predicted_volume = volume(frame, centers), volume(display, estimate)
        same(expected[side]['manual'], reference_volume)
        same(expected[side]['predicted'], predicted_volume)
        same(expected[side]['relative'], predicted_volume / reference_volume - 1)
        result[side] = (estimate, display, segmentation.shape), (centers, frame, obj.shape[::-1])
    for n in range(2):
        values = [locate(result[s][n][1], result[s][n][0]).mean(axis=0)[2] for s in ORDER]
        require(values[0] < values[1], 'Side identities disagree')
    for k in ('manual', 'predicted'):
        same(expected['both'][k], sum(expected[s][k] for s in ORDER))
    same(expected['both']['relative'], expected['both']['predicted'] / expected['both']['manual'] - 1)
    return result


def grid_counts(origin, destination, transform):
    """Enumerate destination centers around the source. Test membership by direct lookup."""
    a, A, shape_a = origin
    b, B, shape_b = destination
    mapping = np.linalg.inv(B) @ transform @ A
    pull = np.linalg.inv(A) @ np.linalg.inv(transform) @ B
    center = locate(mapping, a)
    widths = np.array(list(product([-.5, .5], repeat=3)))
    corners = locate(mapping, widths) - mapping[:3, 3]
    lo = center.min(axis=0) + corners.min(axis=0)
    hi = center.max(axis=0) + corners.max(axis=0)
    if np.any(lo < -.500001) or np.any(hi > np.asarray(shape_b) - .499999):
        return None
    # Full-grid integer index codes. No interpolation library or region crops.
    start = np.maximum(0, np.floor(lo).astype(int) - 1)
    end = np.minimum(shape_b, np.ceil(hi).astype(int) + 2)
    inner = np.indices(tuple(end[1:] - start[1:])).reshape(2, -1).T + start[1:]
    occupied = np.zeros(shape_a, dtype=bool)
    occupied[tuple(a.T)] = True
    hits = np.zeros(shape_b, dtype=bool)
    hits[tuple(b.T)] = True
    total = intersection = 0
    pos = np.empty((len(inner), 3), dtype='i4')
    pos[:, 1:] = inner
    for k in range(start[0], end[0]):
        pos[:, 0] = k
        ix = np.floor(locate(pull, pos) + .5).astype('i4')
        good = np.all((ix >= 0) & (ix < shape_a), axis=1)
        inside = occupied[tuple(ix[good].T)]
        total += int(np.count_nonzero(inside))
        intersection += int(np.count_nonzero(inside & hits[tuple(pos[good].T)]))
    return total, len(b), intersection


def scores(result):
    x, y, hit = result
    return {'dice': 2 * hit / (x+y), 'covered': hit / y, 'inside': hit / x}


def audit_one(data, transform, saved):
    n = 0
    for name in (*AXES, 'inverse'):
        m = np.array(transform, dtype='d')
        if name == 'inverse':
            m = np.linalg.inv(m)
        else:
            m[:3, 3] += AXES[name]
        separate = {}
        for s in ORDER:
            (a, b) = data[s]
            separate[s] = grid_counts(b, a, m) if name == 'inverse' else grid_counts(a, b, m)
        if any(t is None for t in separate.values()):
            require(saved[name] is None, 'Censored support counted')
            continue
        separate['both'] = tuple(x + y for x, y in zip(*separate.values(), strict=True))
        require(saved[name] is not None, 'Unexpected missing transformation')
        for s, triple in separate.items():
            entry = saved[name]['counts'][s]
            require(triple == (entry['source'], entry['target'], entry['intersection']),
                    'Mismatch in transferred centers')
            for k, value in scores(triple).items():
                same(value, saved[name]['measures'][s][k])
            n += 1
    return n


def values(record):
    if record['problem']:
        return {}
    s = record['result']
    def dice(key, side='both'):
        a = s[key]['counts'][side]
        return 2*a['intersection']/(a['source']+a['target'])
    a = s['main']['counts']['both']
    value = s['volume']['both']['predicted']/s['volume']['both']['manual'] - 1.
    baseline = dice('main')
    out = dict(dice=baseline, covered=a['intersection']/a['target'],
               inside=a['intersection']/a['source'], left=dice('main', 'L'),
               right=dice('main', 'R'), signed_volume=value, absolute_volume=abs(value))
    if record['qc']:
        out['passing_qc'] = baseline
    if record['cycle']['maximum'] is not None and record['cycle']['maximum'] <= 3.:
        out['unflagged'] = baseline
    if s['inverse'] is not None:
        out.update(inverse=dice('inverse'), direction_change=dice('inverse')-baseline)
    shift = {k: dice(k) for k in list(AXES)[1:] if s[k] is not None}
    out.update(shift)
    if len(shift) == 6:
        mean = fsum(shift.values())/6.
        out.update(shift_low=min(shift.values()), shift_high=max(shift.values()),
                   shift_mean=mean, shift_difference=mean-baseline)
    return out


def verify_statistics(records, results):
    derived = {k: values(row) for k, row in records.items()}
    count = 0
    weights = {}
    require(set(results) == {'3t', '7t', '7t-minus-3t'}, 'Missing field')
    for field, measures in results.items():
        expected = {'dice', 'covered', 'inside', 'left', 'right', 'absolute_volume', 'signed_volume',
                    'passing_qc', 'unflagged', 'inverse', 'direction_change', 'shift_low', 'shift_high',
                    'shift_mean', 'shift_difference'} | (set(AXES) - {'main'})
        require(set(measures) == expected, 'Unexpected set of outcomes')
        for k, row in measures.items():
            if field in ('3t', '7t'):
                xs = [derived[i, field][k] for i in range(1, 21) if k in derived[i, field]]
            else:
                xs = [derived[i, '7t'][k] - derived[i, '3t'][k] for i in range(1, 21)
                      if k in derived[i, '7t'] and k in derived[i, '3t']]
            n = len(xs)
            require(row['n'] == n, 'Wrong number of eligible pairs')
            if k == 'dice':
                if field == '7t-minus-3t':
                    # Reconstruct extremes from the two independent field totals.
                    a, b = results['7t']['dice']['bounds'], results['3t']['dice']['bounds']
                    lower, upper = a[0]-b[1], a[1]-b[0]
                else:
                    lower, upper = fsum(xs)/20., (fsum(xs)+20-n)/20.
                same(lower, row['bounds'][0])
                same(upper, row['bounds'][1])
            if not n:
                require(row['interval'] is None and row['mean'] is None, 'Empty estimate')
            else:
                same(fsum(xs) / n, row['mean'])
                if n not in weights:
                    samples = np.random.default_rng(26075713).integers(n, size=(10000, n))
                    bins = (samples + np.arange(10000)[:, None]*n).ravel()
                    weights[n] = np.bincount(bins, minlength=10000*n).reshape(10000, n)
                simulated = np.sort(np.einsum('ij,j->i', weights[n], np.array(xs, dtype=float))/n)
                for frac, reported in zip((.025, .975), row['interval'], strict=True):
                    z = frac*9999
                    t, d = int(z), z-int(z)
                    same(simulated[t]*(1-d) + d*simulated[t+1], reported)
            count += 1
    return count


def run(root):
    src, out, files, accepted, poses, method, dest = study.setup(root)
    proof = digest(dest/'method.json')
    result = read(dest/'summary.json')
    require(result['method'] == read(dest/'method.json') == method, 'Result provenance changed')
    require(study.release.verify(root, ('3t', '7t', 'manual')) == 101, 'Inputs changed')
    rows = {}
    counts = 0
    for j, pair in enumerate(masks.SCHEDULE):
        key = masks.key(*pair)
        file = dest/(key+'.json')
        require(digest(file) == result['records'][key], 'Result row changed')
        row = read(file)
        require(row['method'] == proof and row['key'] == key, 'Wrong file identity')
        item = rows[pair] = row['item']
        require(item['estimate'] == accepted[j]['accepted'] and item['qc'] == accepted[j].get('quality'),
                'Unexpected quality indicator')
        pose = poses[pair]
        require(item['forward'] == (pose.get('forward') is not None)
                and item['reverse'] == (pose.get('reverse') is not None)
                and item['cycle'] == pose.get('cycle', dict(center=None, maximum=None, flagged=True)),
                'Registration status changed')
        if 'result' in item:
            require(item['forward'] and item['estimate'], 'Measurement without both inputs')
            result0 = item['result']
            data = load_arrays(src, out, *pair, result0['volume'])
            counts += audit_one(data, poses[pair]['forward']['matrix'], result0)
            require((item['problem'] is None) == (result0['main'] is not None), 'Missingness mismatch')
        else:
            require(item == study.analyze(src, out, files, pair, accepted[j], poses[pair])
                    and item['problem'] is not None, 'Failure could not be reproduced')
        if (j+1) % 5 == 0:
            print('Paired overlap audit', j+1, 'of 40', flush=True)
    checked = verify_statistics(rows, result['results'])
    require(study.aggregate(rows)['flow'] == result['flow'], 'Changed quality totals')
    masks.lock(dest/'recheck.json', dict(outcome=digest(dest/'summary.json'),
        cases=len(rows), count_sets=counts, statistics=checked, method=digest(Path(__file__))))
    print('Verified', len(rows), 'records,', counts, 'overlap triples and', checked, 'summaries')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    run(cli.parse_args().root)
