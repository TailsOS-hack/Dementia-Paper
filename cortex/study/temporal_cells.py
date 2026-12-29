"""WHV-L11. Bilateral segmentation fields in the 1 mm superior/anterior/right grid.

The temporary crop and every measurement are private. There is one pair of
boxes per person. Neither side is a training example on its own.
"""
from __future__ import annotations

import numpy as np

from cortex import geometry
from cortex.study.center_space import labels_ok
from cortex.study.prepare import require


BOX = (48, 64, 48)
FINE = (24, 32, 24)
LOW = (6, 8, 6)
SHAPE = (2, 8, *FINE)
CODES = ((3, 42), (2, 41), (4, 43), (17, 53), (5, 44), (18, 54), (24,))
HIPPO = (17, 53)
MINIMUM = 10
ORDER = ('cortex', 'white', 'lateral', 'hippocampus', 'inferior_horn',
         'amygdala', 'csf', 'other')
ARMS = ('Fine', 'Coarse')


def boxes(labels, frame):
    """Zero padding counts cells outside the image even if a margin is black."""
    labels_ok(labels)
    geometry.verify(frame)
    require(np.allclose(frame[:3, :3], np.eye(3), rtol=0, atol=1e-6),
            'Expected an oriented 1 mm label grid')
    groups = np.full(256, 8, np.uint8)
    groups[0] = 0
    for c, tags in enumerate(CODES, 1):
        groups[list(tags)] = c
    values, summary = [], []
    for side, tag in enumerate(HIPPO):
        indices = np.nonzero(labels == tag)
        n = len(indices[0])
        if n < MINIMUM:
            return None, None
        center = np.rint([i.mean() for i in indices]).astype(np.int64)
        start = center - np.array(BOX) // 2
        lo = np.maximum(start, 0)
        hi = np.minimum(start + BOX, labels.shape)
        native = tuple(slice(i, j) for i, j in zip(lo, hi, strict=True))
        view = labels[native]
        dest = tuple(slice(i, j) for i, j in zip(lo-start, hi-start, strict=True))
        out = np.zeros(BOX, dtype=np.uint8)
        out[dest] = groups[view]
        if side == 1:
            out = out[:, :, ::-1]
        values.append(out)
        summary.append(dict(center=center.tolist(), count=n, outside=n-int((view == tag).sum()),
                            padding=int(np.prod(BOX))-view.size,
                            volumes=np.bincount(out.ravel(), minlength=9)[1:].tolist()))
    return np.stack(values), summary


def counts(crops):
    """Store exact integer numerators before division by eight."""
    require(crops.shape == (2, *BOX) and crops.dtype == np.uint8 and crops.max() <= 8,
            'Unexpected temporal field')
    cells = crops.reshape(2, 24, 2, 32, 2, 24, 2)
    fine = np.stack([(cells == i).sum(axis=(2, 4, 6), dtype=np.uint8) for i in range(1, 9)], axis=1)
    require(np.array_equal(fine.sum((1, 2, 3, 4)), (crops > 0).sum((1, 2, 3))),
            'Lost tissue at 2 mm')
    return fine


def coarsen(fine):
    """8 mm cell counts in blocks of four Fine cells along each axis."""
    require(fine.shape == SHAPE and fine.dtype == np.uint8 and (fine.sum(axis=1) <= 8).all(),
            'Invalid tissue numerators')
    return fine.reshape(2, 8, 6, 4, 8, 4, 6, 4).sum(axis=(3, 5, 7), dtype=np.uint16)


def representation(fine, kind):
    require(kind in ARMS, 'Unknown detail level')
    low = coarsen(fine)
    if kind == 'Fine':
        return fine.astype(np.float32) / 8
    coarse = low.astype(np.float32) / 512
    for i in (2, 3, 4):
        coarse = coarse.repeat(4, axis=i)
    require(coarse.shape == fine.shape and
            np.array_equal(coarse.sum((2, 3, 4), dtype=np.float64)*8, fine.sum((2, 3, 4))),
            'Inconsistent volumes after blurring')
    return coarse


def pair(labels, frame):
    y, info = boxes(labels, frame)
    if y is None:
        return None, None
    x = counts(y)
    require(np.array_equal(x.sum((2, 3, 4)), [s['volumes'] for s in info]),
            'Unmatched cell counts')
    for kind in ARMS:
        r = representation(x, kind)
        require(r.shape == SHAPE and np.all(r.sum(1) <= 1), 'Overlapping cell fractions')
    return x, info
