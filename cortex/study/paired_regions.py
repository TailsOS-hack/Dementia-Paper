"""Sparse physical-space, side-preserving hippocampal overlap for WHV-V3."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy import ndimage
from cortex import geometry
from cortex.study import paired_rigid
from cortex.study.prepare import require

SIDES = ('L', 'R')
LABELS = dict(L=17, R=53)
TARGET = (1, 2, 3, 4, 6, 7)
SHIFTS = {f'{k}{direction:+d}': np.eye(3)[axis] * direction
          for (axis, k), direction in product(enumerate('SAR'), (-2, 2))}


class Incomplete(ValueError):
    """Mapped tissue would extend outside the other scan."""


@dataclass(frozen=True)
class Region:
    mask: np.ndarray               # Nonempty rectangular crop
    start: np.ndarray              # Lower corner in the full index grid
    shape: tuple                    # Full array size
    frame: np.ndarray              # Full voxel centers -> physical SAR
    count: int
    center: np.ndarray

    @property
    def local(self):
        return self.frame @ geometry.axis_matrix(self.start, 1.)

    @property
    def volume(self):
        return self.count * abs(float(np.linalg.det(self.frame[:3, :3])))

    def included(self, positions):
        local = positions - self.start
        valid = np.all((local >= 0) & (local < self.mask.shape), axis=1)
        return int(self.mask[tuple(local[valid].T)].sum())


def crop(mask, frame):
    require(mask.ndim == 3 and mask.dtype == bool, 'Expected a binary field')
    geometry.verify(frame)
    require(0 < np.count_nonzero(mask) <= 1_000_000, 'Absent or oversized regional estimate')
    points = np.argwhere(mask)
    start, end = points.min(axis=0), points.max(axis=0) + 1
    region = mask[tuple(slice(a, b) for a, b in zip(start, end, strict=True))].copy()
    center = geometry.apply(frame, points.mean(axis=0))
    return Region(region, start, mask.shape, frame.copy(), len(points), center)


def manual(data, frame):
    """Seven named labels plus background. The entorhinal cortex is label five."""
    require(data.ndim == 3 and data.dtype.kind in 'iuf' and np.isfinite(data).all()
            and data.min() >= 0 and data.max() <= 7, 'Invalid manual labels')
    if data.dtype.kind == 'f':
        require(np.array_equal(data, data.astype(np.uint8)), 'Fractional tracing')
    return crop((data > 0) & (data != 5), frame)


def check_pair(pair):
    require(set(pair) == set(SIDES), 'Need both sides')
    left, right = (pair[k] for k in SIDES)
    require(left.shape == right.shape and np.allclose(left.frame, right.frame, rtol=0, atol=1.e-7),
            'Disagreeing left and right grids')
    require(left.center[2] < right.center[2], 'Inconsistent side codes')
    require(right.included(np.argwhere(left.mask) + left.start) == 0, 'Overlapping sides')
    return pair


def estimated(labels, frame):
    require(labels.ndim == 3 and labels.dtype.kind in 'iu', 'Invalid display labels')
    return check_pair({s: crop(labels == LABELS[s], frame) for s in SIDES})


def project(source, target, forward):
    """Count at the target's centers. Never crop away a misplaced prediction."""
    m = np.linalg.solve(target.frame, paired_rigid.rigid(forward) @ source.local)
    centers = geometry.apply(m, np.argwhere(source.mask))
    half = .5 * np.abs(m[:3, :3]).sum(axis=1)
    low, high = centers.min(axis=0) - half, centers.max(axis=0) + half
    if np.any(low < -.500001) or np.any(high > np.asarray(target.shape) - .499999):
        raise Incomplete('Outside the destination field')
    first = np.ceil(low - 1.e-7).astype(int)
    size = np.floor(high + 1.e-7).astype(int) + 1 - first
    require(np.all(size > 0) and np.prod(size) <= 12_000_000,
            'Unexpected mapped extent')
    inv = np.linalg.solve(m, geometry.axis_matrix(first, 1.))
    mapped = ndimage.affine_transform(source.mask, inv, output_shape=tuple(size),
        mode='grid-constant', order=0, prefilter=False, cval=0)
    points = np.argwhere(mapped) + first
    require(len(points) > 0, 'No mapped support')
    return dict(source=len(points), target=target.count, intersection=target.included(points))


def ratios(values):
    x, y, a = (values[k] for k in ['source', 'target', 'intersection'])
    require(min(x, y) > 0 and 0 <= a <= min(x, y), 'Impossible overlap counts')
    return dict(dice=2.*a/(x+y), covered=a/y, inside=a/x)


def evaluate(source, destination, transform):
    """Combine corresponding-side intersections, penalizing cross-side overlap."""
    counts = {k: project(source[k], destination[k], transform) for k in SIDES}
    counts['both'] = {k: counts['L'][k] + counts['R'][k] for k in counts['L']}
    values = {side: ratios(row) for side, row in counts.items()}
    return dict(counts=counts, measures=values)


def volumes(prediction, reference):
    result = {}
    for s in (*SIDES, 'both'):
        sides = SIDES if s == 'both' else [s]
        x = sum(prediction[k].volume for k in sides)
        y = sum(reference[k].volume for k in sides)
        result[s] = dict(predicted=x, manual=y, relative=(x-y)/y)
    return result


def experiment(prediction, reference, transform):
    transform = paired_rigid.rigid(np.asarray(transform, dtype=float))
    for pair in (prediction, reference):
        check_pair(pair)
    result = dict(volume=volumes(prediction, reference))
    for key, delta in {'main': np.zeros(3), **SHIFTS}.items():
        m = transform.copy()
        m[:3, 3] += delta
        try:
            result[key] = evaluate(prediction, reference, m)
        except Incomplete:
            result[key] = None
    try:
        result['inverse'] = evaluate(reference, prediction, np.linalg.inv(transform))
    except Incomplete:
        result['inverse'] = None
    return result
