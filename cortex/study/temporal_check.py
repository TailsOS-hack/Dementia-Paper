"""WHV-L11. Recount original coordinates using direct integer binning.

This verification does not use the box extractor, channel lookup, floating
centroids, block-mean code or forward coordinate implementation.
"""
from __future__ import annotations

import numpy as np

from cortex.study.prepare import require


def nearest(s, n):
    q, r = divmod(int(s), int(n))
    return q + int(2*r > n or (2*r == n and q % 2 == 1))


def verify(labels, fine, details, coarse):
    mass = np.bincount(labels.ravel(), minlength=61)
    if min(mass[17], mass[53]) < 10:
        require(fine is None and details is None and coarse is None, 'Local coverage mismatch')
        return
    require(isinstance(fine, np.ndarray) and fine.shape == (2, 8, 24, 32, 24)
            and fine.dtype == np.uint8 and isinstance(details, list) and len(details) == 2
            and isinstance(coarse, np.ndarray) and coarse.shape == (2, 8, 6, 8, 6)
            and coarse.dtype == np.uint16, 'Incomplete paired field')
    # Independent direction and channel declarations. Codes absent here are
    # non-background members of the residual class.
    key = {2:1, 3:0, 4:2, 5:4, 17:3, 18:5, 24:6, 41:1, 42:0,
           43:2, 44:4, 53:3, 54:5}
    for side, tag in enumerate([17, 53]):
        # Count total first moments via marginals, so half-voxel ties
        # can be settled exactly in integers.
        mask = labels == tag
        center = []
        axes = []
        for k, radius in enumerate((24, 32, 24)):
            marginal = mask.sum(tuple(j for j in range(3) if j != k))
            center.append(nearest(marginal @ np.arange(len(marginal)), mass[tag]))
            a = np.arange(center[-1]-radius, center[-1]+radius)
            if k == 2 and side:
                a = a[::-1]
            axes.append(np.where((a >= 0) & (a < labels.shape[k]), a, -1))
        frame = labels[np.ix_(*[np.maximum(a, 0) for a in axes])]
        inside = ((axes[0][:, None, None] >= 0) & (axes[1][None, :, None] >= 0)
                  & (axes[2][None, None, :] >= 0))
        frame[~inside] = 0
        i, j, k = np.nonzero(frame)
        values = frame[i, j, k]
        channels = np.full(len(i), 7, int)
        for code, index in key.items():
            channels[values == code] = index
        totals = np.bincount(channels, minlength=8).tolist()
        audit = dict(center=center, count=int(mass[tag]),
                     outside=int(mass[tag] - (values == tag).sum()),
                     padding=int((~inside).sum()), volumes=totals)
        require(details[side] == audit, 'Incorrect placement, support or compartment volume')
        for width, field in [(2, fine), (8, coarse)]:
            shape = field[side].shape
            bins = np.ravel_multi_index((channels, i//width, j//width, k//width), shape)
            direct = np.bincount(bins, minlength=field[side].size).reshape(shape)
            require(np.array_equal(field[side], direct), 'Recount disagrees with local tissue cells')


def verify_offsets(shifts):
    require(len(shifts) == 6 and set(map(tuple, shifts)) == {
        (-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)},
        'Six axis-aligned perturbations required')
