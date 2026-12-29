"""L12. In-memory re-segmentation of training images after a known geometric loss.

These probes stop at input preparation. Never run a disease model on a crop.
"""
from __future__ import annotations

import hashlib
import numpy as np

from cortex import geometry, scan
from cortex.study.prepare import require

SIDES = (('inferior', 'superior'), ('posterior', 'anterior'), ('left', 'right'))
MODES = ('clean', 'short', 'padded')
LIMIT = 180
REASONS = {
    'Brain tissue reaches the scan margin. Check for incomplete coverage.':'margin',
    'Estimated intracranial volume is outside the supported range.':'size',
    'Bilateral structures could not be identified reliably.':'structures',
    'Contrast is inconsistent with a supported T1 MRI.':'contrast',
    'A blank or corrupted frame was found inside the brain.':'blank',
    'Use a complete high-resolution 3D T1 MRI with 0.4–2.0 mm spacing.':'geometry',
    'Use one complete head series with a compact field of view.':'extent',
    'No structures could be estimated for this input.':'empty',
    'The selected volume has insufficient image contrast.':'intensity',
    'Unusable intensity range':'intensity',
}


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def remaining(axis, high, count):
    require(axis in range(3) and type(high) is bool and count>0, 'Unknown side')
    slices = [slice(None)]*3
    slices[axis] = slice(None, -count) if high else slice(count, None)
    return tuple(slices)


def depth(labels, axis, high):
    """Smallest number of whole planes removing at least 1% of the reference."""
    require(labels.ndim==3 and labels.dtype==np.uint8 and axis in range(3), 'Wrong label field')
    hist = np.count_nonzero(labels, axis=tuple(i for i in range(3) if i!=axis))
    total = int(hist.sum())
    require(total>0, 'Empty estimated foreground')
    accumulated = np.cumsum(hist[::-1] if high else hist)
    n = int(np.searchsorted(accumulated, (total+99)//100))+1
    removed = int(accumulated[n-1])
    prior = int(accumulated[n-2]) if n>1 else 0
    require(100*prior<total<=100*removed and n<len(hist) and removed<total,
            'Invalid or nonminimal crop')
    return dict(depth=n, original=total, removed=removed, prior=prior)


def contact(labels):
    return [int(np.count_nonzero(np.take(labels, side, axis=axis)))
            for axis in range(3) for side in (0, -1)]


def borders(volume, labels):
    """Contact on the first three planes inward from each nonconstant border."""
    require(volume.shape==labels.shape and labels.ndim==3 and np.isfinite(volume).all(),
            'Mismatched inputs or nonfinite data')
    result = []
    for axis in range(3):
        other = tuple(j for j in range(3) if j!=axis)
        occupied = np.flatnonzero(volume.max(axis=other)!=volume.min(axis=other))
        profile = np.count_nonzero(labels, axis=other)
        for step in (1,-1):
            if not len(occupied):
                result.append(None)
                continue
            edge = int(occupied[0] if step==1 else occupied[-1])
            n = min(3, len(profile)-edge if step==1 else edge+1)
            result.append(dict(first=edge,
                               areas=[int(profile[edge+j*step]) for j in range(n)]))
    return result


def comparison(old, new):
    require(old.shape==new.shape and old.dtype==new.dtype==np.uint8, 'Not aligned')
    a, b = old>0, new>0
    left = int(np.count_nonzero(a))
    right = int(np.count_nonzero(b))
    require(left>0,'No reference tissue remains')
    overlap = int(np.count_nonzero(a & b))
    union = left+right-overlap
    identical = int(np.count_nonzero((old==new) & a))
    return dict(kept=left, estimated=right, overlap=overlap, identical=identical,
                dice=2*overlap/(left+right), agreement=identical/union,
                volume_change=(right-left)/left)


def scenario(raw, labels, rank, axis=None, mode='clean'):
    """Construct the test input and the old comparison mask separately."""
    require(raw.shape==labels.shape and raw.dtype==np.float32 and labels.dtype==np.uint8 and
            raw.ndim==3 and np.isfinite(raw).all() and rank in range(32), 'Wrong replay input')
    frame = np.eye(4)
    if mode=='clean':
        require(axis is None, 'Unexpected direction for an intact image')
        return raw.copy(), frame, labels.copy(), (slice(None),)*3, dict(mode=mode)
    require(mode in MODES[1:] and axis in range(3), 'Bad simulation')
    high = bool((rank+axis)%2)
    cut = depth(labels, axis, high)
    keep = remaining(axis, high, cut['depth'])
    require(np.count_nonzero(labels[keep])==cut['original']-cut['removed'],
            'Tissue not conserved')
    if mode=='padded':
        image = np.zeros_like(raw)
        target = np.zeros_like(labels)
        image[keep], target[keep] = raw[keep], labels[keep]
        interval = keep
    else:
        image = raw[keep].copy()
        target = labels[keep].copy()
        interval = (slice(None),)*3
        if not high:
            frame[axis, 3] = cut['depth']
    details = dict(mode=mode, axis=axis, high=high, face=SIDES[axis][high], **cut)
    return image, frame, target, interval, details


def observed(image, reference, retained, plan, estimated):
    areas = contact(estimated)
    edges = borders(image, estimated)
    inside = estimated[retained]
    on_cut = None
    if plan['mode']!='clean':
        on_cut = contact(inside)[2*plan['axis']+int(plan['high'])]
    extra = np.count_nonzero(estimated)-np.count_nonzero(inside)
    candidate = None if None in edges else any(max(r['areas'])>=LIMIT for r in edges)
    return dict(current=areas, alert=max(areas)>=LIMIT, border=edges, candidate=candidate,
                at_cut=on_cut, padding=int(extra), **comparison(reference[retained], inside))


def process(image, frame, reference, retained, plan, original_x=None):
    """Reference labels are used only for comparison after independent estimation."""
    x = actual = None
    try:
        structures = scan.isolate(image, frame)
        actual = structures.original_labels
        x = geometry.prepare(image, actual, frame).features
        outcome = 'prepared'
    except ValueError as error:
        if str(error) not in REASONS:
            raise
        outcome = REASONS[str(error)]
    if plan['mode']=='clean':
        require(outcome=='prepared' and np.array_equal(actual, reference) and
                np.array_equal(x, original_x), 'Clean preparation did not reproduce')
    metrics = None if actual is None else observed(image, reference, retained, plan, actual)
    if outcome in ('prepared','margin'):
        require(metrics is not None and metrics['alert']==(outcome=='margin'),
                'Margin measurement or preparation changed')
    return dict(outcome=outcome, metrics=metrics), actual
