"""Local research segmentation of a complete head in RAS+ orientation.

The unmodified QSMxT SynthSeg 2.0 ONNX model runs on CPU. The surrounding
preprocessing, overlapping tiles and postprocessing are application-specific.
See atlas/README.md for provenance, limitations and redistribution terms.
"""
from __future__ import annotations

import hashlib
import itertools
import math
import os
from pathlib import Path
import threading

import numpy as np
from scipy import ndimage as ndi


MODEL = Path(__file__).resolve().parent / 'atlas' / 'synthseg-2.0.onnx'
MODEL_DIGEST = 'c0a09b745d50527fceb36f2a6876991a8e41a11b3daa6eb1aa368c69a96d76d1'
_INFERENCE = threading.Lock()

# Sorted unique FreeSurfer IDs from the SynthSeg 2.0 segmentation label table.
# These are the channel indices' target values, not a contiguous enumeration.
LABELS = {
    0: 'Background',
    2: 'Left cerebral white matter', 3: 'Left cerebral cortex',
    4: 'Left lateral ventricle', 5: 'Left inferior lateral ventricle',
    7: 'Left cerebellar white matter', 8: 'Left cerebellar cortex',
    10: 'Left thalamus', 11: 'Left caudate', 12: 'Left putamen',
    13: 'Left pallidum', 14: 'Third ventricle', 15: 'Fourth ventricle',
    16: 'Brainstem', 17: 'Left hippocampus', 18: 'Left amygdala',
    24: 'Cerebrospinal fluid', 26: 'Left accumbens area',
    28: 'Left ventral diencephalon',
    41: 'Right cerebral white matter', 42: 'Right cerebral cortex',
    43: 'Right lateral ventricle', 44: 'Right inferior lateral ventricle',
    46: 'Right cerebellar white matter', 47: 'Right cerebellar cortex',
    49: 'Right thalamus', 50: 'Right caudate', 51: 'Right putamen',
    52: 'Right pallidum', 53: 'Right hippocampus', 54: 'Right amygdala',
    58: 'Right accumbens area', 60: 'Right ventral diencephalon',
}
_IDS = np.array(sorted(LABELS), dtype=np.uint8)


def _series(size: int):
    """Candidate tile layouts. Keep at least 32 mm of overlap on internal faces."""
    full = (size + 31) // 32 * 32
    yield max(128, full), [0]
    for width in range(128, full, 32):
        count = math.ceil((size - width) / (width - 32)) + 1
        yield width, np.rint(np.linspace(0, size - width, count)).astype(int).tolist()


def _layout(shape):
    # Limit the large intermediate tensors of 3D CPU convolutions. Prefer wide
    # fields of view and avoid splitting the left/right axis when costs tie.
    options = []
    for combo in itertools.product(*map(_series, shape)):
        sizes, starts = zip(*combo)
        voxels = math.prod(sizes)
        if voxels <= 160 * 160 * 128:
            n = math.prod(map(len, starts))
            options.append(((n * voxels, n, len(starts[0]), -min(sizes)), sizes, starts))
    _, sizes, starts = min(options)
    return sizes, starts


def _window(width, start, total):
    # Half-cosine crossfade on internal tile faces. Leave outer faces unchanged.
    weights = np.ones(width, dtype=np.float32)
    ramp = np.sin(np.arange(1, 33, dtype=np.float32) * (np.pi / 66)) ** 2
    if start:
        weights[:32] = ramp
    if start + width < total:
        weights[-32:] = ramp[::-1]
    return weights


def _predict(data):
    import onnxruntime as ort

    if not MODEL.is_file():
        raise RuntimeError('The bundled SynthSeg 2.0 model is missing. Restore the atlas folder.')
    with MODEL.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != MODEL_DIGEST:
            raise RuntimeError('The bundled SynthSeg model failed its file integrity check.')
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = min(6, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    net = ort.InferenceSession(str(MODEL), sess_options=opts, providers=['CPUExecutionProvider'])
    sizes, starts = _layout(data.shape)
    pad = [(max(0, w - s) // 2, (max(0, w - s) + 1) // 2) for s, w in zip(data.shape, sizes)]
    image = np.pad(data, pad)
    # Accumulate only the original field of view, without retaining an extra
    # margin of padded voxels or any per-tile model sessions.
    votes = np.zeros((*data.shape, len(_IDS)), dtype=np.float32)
    norms = np.zeros(data.shape, dtype=np.float32)
    for pos in itertools.product(*starts):
        section = tuple(slice(s, s + w) for s, w in zip(pos, sizes))
        tile = np.ascontiguousarray(image[section], dtype=np.float32)
        out = net.run(None, {'image': tile[None, ..., None]})[0][0]
        if out.shape != (*sizes, len(_IDS)):
            raise RuntimeError('Unexpected SynthSeg output dimensions.')
        windows = [_window(w, s, t) for w, s, t in zip(sizes, pos, image.shape)]
        gains = windows[0][:,None,None] * windows[1][None,:,None] * windows[2][None,None,:]
        inside = tuple(slice(p[0], w - p[1]) for w, p in zip(sizes, pad))
        dest = tuple(slice(s, s + w - sum(p)) for s, w, p in zip(pos, sizes, pad))
        norms[dest] += gains[inside]
        out *= gains[..., None]
        votes[dest] += out[inside]
        del out, tile, gains
    del net
    # Foreground mass above 25%, then retain the largest connected component.
    # Argmax is invariant to division by the sum of blend weights.
    foreground = votes[..., 0] < (0.75 * norms)
    cc, n = ndi.label(foreground)
    if n == 0:
        raise ValueError('No brain region found. Check that the input is a complete structural head MRI.')
    main = 1 + np.bincount(cc.ravel())[1:].argmax()
    hard = _IDS[votes.argmax(axis=-1)]
    hard[(cc != main) | (votes.max(axis=-1) <= 0.2 * norms)] = 0
    return hard


def segment(volume, spacing):
    """Return uint8 labels in the input [z, y, x] grid, a lookup and the method.

    Input must be an isotropic RAS+ uint8 array with a complete head, scaled to
    0–255. Coordinates increase toward superior, anterior, right respectively.
    Spacing is the physical distance in millimetres between adjacent samples.
    """
    data = np.asarray(volume)
    spacing = float(spacing)
    if data.dtype != np.uint8 or data.ndim != 3 or min(data.shape) < 2:
        raise ValueError('Expected a three-dimensional uint8 head volume.')
    if not np.isfinite(spacing) or not 0.25 <= spacing <= 4:
        raise ValueError('Expected isotropic spacing of 0.25 to 4 mm.')
    if data.size > 80_000_000 or max(data.shape) * spacing > 450:
        raise ValueError('The field of view exceeds this educational CPU build’s limit.')
    # Crop only empty planes, never slice into the tissue to fit the network.
    # The model takes RAS+ [x, y, z], while the DICOM reader returns [z, y, x].
    xyz = data.transpose(2, 1, 0)
    region = []
    for axis in range(3):
        present = np.flatnonzero(xyz.max(axis=tuple(i for i in range(3) if i != axis)) > 0)
        if not present.size:
            raise ValueError('No image signal in the selected volume.')
        region.append(slice(int(present[0]), int(present[-1]) + 1))
    region = tuple(region)
    source = xyz[region]
    shape = tuple(round((s - 1) * spacing) + 1 for s in source.shape)
    if min(shape) < 64 or max(shape) > 320 or math.prod(shape) > 19_000_000:
        raise ValueError('Use one complete head series with a compact field of view.')
    low, high = np.percentile(data, (0.5, 99.5))
    if high <= low:
        raise ValueError('The selected volume has insufficient image contrast.')
    with _INFERENCE:
        image = source.astype(np.float32)
        image -= float(low)
        image /= float(high - low)
        np.clip(image, 0, 1, out=image)
        if image.shape != shape:
            image = ndi.zoom(image, np.divide(shape, image.shape), order=1, prefilter=False)
        result = _predict(image)
        if result.shape != source.shape:
            result = ndi.zoom(result, np.divide(source.shape, result.shape), order=0, prefilter=False)
    labels = np.zeros(data.shape, dtype=np.uint8)
    labels.transpose(2, 1, 0)[region] = result
    if not labels.any():
        raise ValueError('No structures could be estimated for this input.')
    return labels, LABELS.copy(), (
        'SynthSeg 2.0 (Billot et al., QSMxT ONNX export) · CPU · 1 mm overlapping tiles · '
        '32 anatomical labels plus background. Research estimates only.'
    )
