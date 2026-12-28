"""Optional 68-region SynthSeg cortical parcellation on the native Cortex grid.

The Tractometry ONNX export accepts an image and a two-channel cortical mask.
The calling application supplies the existing SynthSeg segmentation in physical
RAS+ orientation, with the z coordinate first. See fine/README.md for credits.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import threading

import numpy as np
from scipy import ndimage as ndi

MODEL = Path(__file__).resolve().parent / "fine" / "synthseg2pc_only.onnx"
SHA256 = "a952b6b3c1fb3c0a63da0ae78bebec314f9fecbcb4cfcf51f8919c3de1edbff0"
_LOCK = threading.Lock()

# Network indices 1..34, then 35..68. Index 0 is background. In the
# application's labelmap each parcel uses its network index plus 100.
_REGIONS = (
    "banks of superior temporal sulcus", "caudal anterior cingulate",
    "caudal middle frontal gyrus", "cuneus", "entorhinal cortex",
    "fusiform gyrus", "inferior parietal lobule", "inferior temporal gyrus",
    "isthmus of cingulate gyrus", "lateral occipital cortex",
    "lateral orbitofrontal cortex", "lingual gyrus", "medial orbitofrontal cortex",
    "middle temporal gyrus", "parahippocampal gyrus", "paracentral lobule",
    "pars opercularis", "pars orbitalis", "pars triangularis", "pericalcarine cortex",
    "postcentral gyrus", "posterior cingulate", "precentral gyrus", "precuneus",
    "rostral anterior cingulate", "rostral middle frontal gyrus",
    "superior frontal gyrus", "superior parietal lobule",
    "superior temporal gyrus", "supramarginal gyrus", "frontal pole", "temporal pole",
    "transverse temporal gyrus", "insula",
)
LABELS = {101 + i + 34 * h: side + " " + name
          for h, side in enumerate(("Left", "Right")) for i, name in enumerate(_REGIONS)}


def _infer(tensor):
    import onnxruntime as ort

    if not MODEL.is_file():
        raise FileNotFoundError("Optional cortical parcellation model is unavailable.")
    with MODEL.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise RuntimeError("Optional cortical model failed the file integrity check.")
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False
    opts.intra_op_num_threads = min(6, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(MODEL), sess_options=opts, providers=['CPUExecutionProvider'])
    result = model.run(None, {model.get_inputs()[0].name: tensor})[0]
    if result.shape != (1, *tensor.shape[2:]) or result.dtype != np.uint8 or result.max() > 68:
        raise RuntimeError("Unexpected cortical parcellation result.")
    return result[0]


def _full_field(image, cortex, spacing):
    # Preserve the complete cortical context in a single forward pass. This
    # crop differs from pyAFQ's fixed 256-cube, reducing CPU memory demand.
    box = ndi.find_objects(cortex.astype(np.uint8), max_label=1)[0]
    if box is None:
        raise ValueError('No cortical mask is available.')
    shape = np.asarray([s.stop - s.start for s in box])
    needed = (shape - 1) * spacing + 1
    if np.any(needed < 64):
        raise ValueError("The cortical field is too small for parcellation.")
    dims = np.maximum(np.ceil((needed + 12) / 16).astype(int) * 16, 128)
    if math.prod(dims.tolist()) > 6_400_000:
        raise ValueError("The full cortex exceeds the optional model's CPU memory limit.")
    midpoint = np.asarray([(s.start + s.stop - 1) / 2 for s in box])
    origin = midpoint - (dims - 1) / (2 * spacing)
    tensor = np.empty((1, 3, *dims), dtype=np.float32)
    for source, channel, order in ((image, 0, 1), (cortex, 2, 0)):
        ndi.affine_transform(source, np.eye(3) / spacing, offset=origin,
                             output=tensor[0, channel], order=order, prefilter=False)
    lo, hi = np.percentile(tensor[0, 0], (2, 98))
    if hi <= lo:
        raise ValueError("Insufficient T1 contrast for cortical parcellation.")
    tensor[0, 0] -= float(lo)
    tensor[0, 0] /= float(hi - lo)
    np.clip(tensor[0, 0], 0, 1, out=tensor[0, 0])
    np.subtract(1, tensor[0, 2], out=tensor[0, 1])
    raw = _infer(tensor)
    return ndi.affine_transform(raw, np.eye(3) * spacing, offset=-origin * spacing,
                                output_shape=image.shape, order=0, prefilter=False)


def parcellate(display, labels, spacing):
    """Return a new full uint8 labelmap, additional label names, and provenance.

    IDs 101..134 replace only left cortex (3) and IDs 135..168 only right
    cortex (42). Background or conflicting predictions keep the parent label.
    No noncortical voxel or original array is modified.
    """
    image, base = np.asarray(display), np.asarray(labels)
    step = float(spacing)
    if (image.ndim != 3 or image.shape != base.shape or image.dtype != np.uint8
            or base.dtype != np.uint8 or not image.size or image.size > 80_000_000
            or not np.isfinite(step) or not 0.25 <= step <= 4 or base.max() > 60):
        raise ValueError('Expected same-grid uint8 T1 and primary SynthSeg labels.')
    left, right = base == 3, base == 42
    if not left.any() or not right.any():
        raise ValueError('Bilateral cortical labels are needed.')
    with _LOCK:
        idx = _full_field(image.T, (left | right).T, step).T
    assigned_left = left & (idx >= 1) & (idx <= 34)
    assigned_right = right & (idx >= 35) & (idx <= 68)
    # Guard against empty predictions, gross input errors or a reversed axis.
    # The threshold is an engineering check, not a validated quality measure.
    if any(a.sum() < b.sum() * .5 for a, b in ((assigned_left, left), (assigned_right, right))):
        raise RuntimeError('Insufficient hemisphere agreement. Use the base segmentation.')
    take = assigned_left | assigned_right
    out = base.copy()
    out[take] = idx[take] + 100
    return out, LABELS.copy(), (
        'SynthSeg 2.0 cortical parcellation (Billot et al., Tractometry ONNX export) · '
        'Desikan-Killiany, up to 34 labels per hemisphere. Disagreements retain coarse cortex.'
    )
