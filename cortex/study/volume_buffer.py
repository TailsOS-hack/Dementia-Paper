"""WHV-V6. Offline bounded vote accumulation. Never changes the viewer or past scans."""
from __future__ import annotations

from itertools import product
from math import prod
from numbers import Integral
import os

import numpy as np
from scipy import ndimage as ndi

from cortex import anatomy
from cortex.study.prepare import digest, require


MAX_BOX = 24_000_000
MAX_SECTION = 19_000_000
TILE_CAP = 160 * 160 * 128


class Limit(ValueError):
    """An input outside the fixed engineering study limits."""


def footprint(shape, sizes, starts, labels):
    """Sizes are XYZ. Padded voxels never need a vote in the original coordinates."""
    if len(shape) != 3 or len(sizes) != 3 or len(starts) != 3:
        raise ValueError('Expected three axes')
    if not all(isinstance(v, Integral) and not isinstance(v, bool) and v > 0
               for v in (*shape, *sizes, labels)):
        raise ValueError('Invalid array dimensions')
    shape = tuple(map(int, shape))
    sizes = tuple(map(int, sizes))
    if min(sizes) < 32 or prod(sizes) > TILE_CAP or not 2 <= labels <= 256:
        raise ValueError('Invalid tile or channel count')
    if min(shape) < 2 or max(shape) > 420 or prod(shape) > MAX_BOX:
        raise Limit('Unsupported nonempty field')
    for locations, n, w in zip(starts, shape, sizes):
        if not len(locations) or not all(isinstance(z, Integral) and not isinstance(z, bool)
                                         for z in locations):
            raise ValueError('Invalid tile starting positions')
        if locations[0] != 0 or locations[-1] != max(0, n-w):
            raise ValueError('Missing outermost tile')
        if any(not 0 < b-a <= w for a, b in zip(locations, locations[1:])):
            raise ValueError('Repeated, out of order or missing tile')
    count = min(sizes[0], shape[0])
    section = count * shape[1] * shape[2]
    if section > MAX_SECTION:
        raise Limit('Rolling section exceeds original vote budget')
    scale = np.dtype('f4').itemsize * (int(labels) + 1)
    return dict(planes=count, sections=len(starts[0]), tiles=prod(map(len, starts)),
                dense=prod(shape)*scale, rolling=section*scale)


def finish(foreground, hard):
    """Choose the largest component across *all* slabs using the original tie rule."""
    cc, n = ndi.label(foreground)
    if n == 0:
        raise Limit('No connected foreground')
    selected = 1 + np.bincount(cc.ravel())[1:].argmax()
    hard[cc != selected] = 0
    return hard


def blend(data, sizes, starts, predict, labels, capture=None):
    """Process x in the original order, committing planes before the next x start."""
    if data.ndim != 3 or data.dtype != np.float32 or not np.isfinite(data).all():
        raise ValueError('Expected a finite float32 volume')
    if (labels.ndim != 1 or labels.dtype != np.uint8 or len(labels) < 2 or labels[0] != 0 or
            not np.all(labels[1:] > labels[:-1])):
        raise ValueError('Invalid ordered label table')
    report = footprint(data.shape, sizes, starts, len(labels))
    sx, sy, sz = data.shape
    count = report['planes']
    pad = [(max(0, w-n)//2, (max(0, w-n)+1)//2) for n, w in zip(data.shape, sizes)]
    image = np.pad(data, pad) if any(sum(d) for d in pad) else data
    inner = tuple(slice(lo, w-hi) for w, (lo, hi) in zip(sizes, pad))
    live = tuple(w-lo-hi for w, (lo, hi) in zip(sizes, pad))
    votes = np.zeros((count, sy, sz, len(labels)), np.float32)
    norm = np.zeros((count, sy, sz), np.float32)
    require(votes.nbytes + norm.nbytes == report['rolling'], 'Accumulator size mismatch')
    hard = np.empty(data.shape, np.uint8)
    brain = np.empty(data.shape, bool)
    done = 0
    for layer, x in enumerate(starts[0]):
        require(done == x, 'Inconsistent first-axis coverage')
        for y, z in product(*starts[1:]):
            pos = (x, y, z)
            src = tuple(slice(i, i+w) for i, w in zip(pos, sizes))
            dest = tuple(slice(i, i+w) for i, w in zip((0, y, z), live))
            tile = np.ascontiguousarray(image[src], dtype=np.float32)
            out = predict(tile)
            if (out.dtype != np.float32 or out.shape != (*sizes, len(labels)) or
                    not out.flags.writeable or np.shares_memory(out, tile)):
                raise ValueError('Invalid output buffer')
            weights = [anatomy._window(w, i, n) for w, i, n in zip(sizes, pos, image.shape)]
            gains = weights[0][:,None,None]*weights[1][None,:,None]*weights[2][None,None,:]
            norm[dest] += gains[inner]
            # Bound transient validity checks, including model outputs in the padding.
            for p in range(0, len(out), 16):
                if not np.isfinite(out[p:p+16]).all():
                    raise ValueError('Nonfinite model output')
            out *= gains[..., None]
            votes[dest] += out[inner]
            del out, gains, tile
        boundary = int(starts[0][layer+1]) if layer+1 < len(starts[0]) else sx
        step = boundary-x
        require(0 < step <= count, 'Improper commit interval')
        # Small contiguous batches also bound transient argmax storage.
        for lower in range(0, step, 16):
            upper = min(step, lower+16)
            target = slice(x+lower, x+upper)
            v, w = votes[lower:upper], norm[lower:upper]
            if not (np.isfinite(v).all() and np.isfinite(w).all() and (w > 0).all()):
                raise ValueError('Invalid or uncovered accumulated voxels')
            if capture is not None:
                capture(target, v.copy(), w.copy())
            brain[target] = v[..., 0] < (0.75*w)
            hard[target] = labels[v.argmax(axis=-1)]
            hard[target][v.max(axis=-1) <= 0.2*w] = 0
        done = boundary
        if done < sx:
            # Copy forward by plane. A whole-window assignment can allocate a temporary slab.
            keep = count-step
            for j in range(keep):
                votes[j] = votes[j+step]
                norm[j] = norm[j+step]
            votes[keep:] = 0
            norm[keep:] = 0
    require(done == sx, 'Incomplete slab coverage')
    del v, w, votes, norm
    return finish(brain, hard), report

def model():
    import onnxruntime as ort
    require(digest(anatomy.MODEL) == anatomy.MODEL_DIGEST, 'Unexpected atlas weights')
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = min(6, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(anatomy.MODEL), sess_options=opts,
                                providers=['CPUExecutionProvider'])


def box(volume):
    if volume.dtype != np.uint8 or volume.ndim != 3:
        raise ValueError('Expected a three-dimensional uint8 display volume')
    if min(volume.shape) < 64 or volume.size > 38_000_000 or max(volume.shape) > 420:
        raise Limit('Unsupported display field')
    xyz = volume.transpose(2, 1, 0)
    cuts = []
    for axis in range(3):
        ids = np.flatnonzero(xyz.max(axis=tuple(j for j in range(3) if j != axis)) > 0)
        if not ids.size:
            raise Limit('Empty volume')
        cuts.append(slice(int(ids[0]), int(ids[-1])+1))
    cuts = tuple(cuts)
    shape = xyz[cuts].shape
    if min(shape) < 64 or prod(shape) > MAX_BOX:
        raise Limit('Unsupported nonempty volume')
    return cuts, shape


def compute(volume):
    """Only the separate V3 display for the 1 mm study. No rescaling to fit a budget."""
    cuts, shape = box(volume)
    sizes, starts = anatomy._layout(shape)
    footprint(shape, sizes, starts, len(anatomy._IDS))
    low, high = np.percentile(volume, (0.5, 99.5))
    if high <= low:
        raise Limit('Insufficient image contrast')
    with anatomy._INFERENCE:
        image = volume.transpose(2, 1, 0)[cuts].astype(np.float32)
        image -= float(low)
        image /= float(high - low)
        np.clip(image, 0, 1, out=image)
        net = model()
        def predict(tile):
            return net.run(None, {'image': tile[None, ..., None]})[0][0]
        result, report = blend(image, sizes, starts, predict, anatomy._IDS)
        del net
    if not result.any():
        raise Limit('Empty final mask')
    mask = np.zeros(volume.shape, dtype=np.uint8)
    mask.transpose(2, 1, 0)[cuts] = result
    return mask, report
