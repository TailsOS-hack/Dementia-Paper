"""Native-frame intensity sensitivity for the *existing* research score.

Hold the tissue estimates, intensity reference values, and geometry fixed. For
the normalized signal u, the first channel of the network is x = P u. The
adjoint P^T transports d score / d x back to the acquired pixels. This is
different from interpolating Grad-CAM or differentiating the segmentation.
"""
from __future__ import annotations
import itertools

import numpy as np
import torch

from cortex.geometry import apply, check, reduce_axis
from cortex.inference import TOLERANCE
from cortex.networks import score

FLOOR = 1e-12


def intensity_gradient(ensemble, features, expected):
    """Differentiate the exact calibrated ensemble output at a single scan."""
    with torch.enable_grad():
        x = ensemble._input(features).detach().requires_grad_(True)
        check(len(x) == 1 and ensemble.arm != 'N', 'Expected one common-grid input.')
        y = score([m(x) for m in ensemble.models], ensemble.slope, ensemble.offset)
        actual = y.detach().item()
        check(abs(actual-expected) <= TOLERANCE and
              (actual >= ensemble.threshold) == (expected >= ensemble.threshold),
              'Sensitivity and prediction disagree.')
        grad = torch.autograd.grad(y[0], x)[0][0, 0].detach().numpy().copy()
    check(np.isfinite(grad).all(), 'Invalid intensity gradients.')
    return grad


def orthogonal(projector, grad, mask):
    """Transpose the three interval reductions, then undo orientation."""
    data = grad
    for j in (2, 1, 0):
        data = reduce_axis(data, projector.matrices[j].T.tocsr(), j)
    data = np.transpose(data, projector.orientation[:, 0].astype(int))
    data = np.flip(data, axis=tuple(np.flatnonzero(projector.orientation[:, 1] < 0)))
    check(data.shape == mask.shape, 'Mismatched source coordinates.')
    # Stream the summaries so no extra full-size native maps are retained.
    signed = np.zeros(len(data))
    absolute = np.zeros(len(data))
    for i, plane in enumerate(data):
        values = plane[mask[i]]
        signed[i] = values.sum(dtype='d')
        absolute[i] = np.abs(values).sum(dtype='d')
    return signed, absolute


def oblique(projector, grad, mask):
    """Transpose the same eight physical samples per source voxel as push()."""
    signed = np.zeros(len(mask))
    absolute = np.zeros(len(mask))
    deltas = [projector.mapping[:3,:3] @ frac for frac in
              itertools.product((-.25, .25), repeat=3)]
    # Limit memory even for large native matrices.
    for i in range(len(mask)):
        flat = np.flatnonzero(mask[i])
        for k in range(0, len(flat), 65536):
            y, x = np.unravel_index(flat[k:k+65536], mask[i].shape)
            coords = np.stack((np.full_like(x, i), y, x), axis=1)
            mid = apply(projector.mapping, coords)
            values = np.zeros(len(x))
            for delta in deltas:
                target = np.floor(mid + delta + .5).astype('i')
                check(((target >= 0) & (target < projector.target)).all(),
                      'Tissue falls outside model input.')
                values += grad[tuple(target.T)]
            values *= projector.ratio / 8.
            signed[i] += values.sum()
            absolute[i] += np.abs(values).sum()
    return signed, absolute


def profile(projector, grad, tissue, reduced_mask):
    mask = np.asarray(tissue, dtype=bool)
    check(mask.shape == projector.shape and grad.shape == projector.target == reduced_mask.shape,
          'Unexpected source or target grid.')
    check(np.isfinite(grad).all() and np.isfinite(reduced_mask).all(),
          'Invalid input to sensitivity projection.')
    pixels = mask.sum(axis=(1,2))
    check(np.any(pixels > 0), 'No tissue to inspect.')
    method = orthogonal if projector.axis else oblique
    signed, absolute = method(projector, grad, mask)
    # <g, P m> = <P^T g, m>. Scale the tolerance by a cancellation-safe norm.
    forward = grad.astype('d') * reduced_mask
    error = abs(float(forward.sum() - signed.sum()))
    denominator = max(float(np.abs(forward).sum()), float(absolute.sum()), FLOOR)
    check(error <= 5e-6 * denominator, 'Native sensitivity failed a projection check.')
    check(np.all(absolute[pixels == 0] == 0), 'Unexpected background response.')
    total = float(absolute.sum())
    check(np.isfinite(total), 'Sensitivity projection failed.')
    active = (absolute > FLOOR)
    shares = np.zeros_like(absolute)
    count = None
    if total > FLOOR and active.any():
        shares = absolute / total
        count = 1 + int(np.searchsorted(np.cumsum(np.sort(shares)[::-1]), .90))
    return dict(pixels=pixels.tolist(), shares=shares.tolist(), total=total,
                active=int(active.sum()), frames_for_90=count, error=error,
                brain=int((pixels>0).sum()), acquired=len(mask))


def source_profile(ensemble, case, native_labels, probability):
    x = case.features if ensemble.arm == 'E' else case.features[:1]
    g = intensity_gradient(ensemble, x, probability)
    result = profile(case.projector, g, native_labels > 0, case.features[1])
    check(all(result[k] == case.coverage[k] for k in ('acquired','brain')),
          'Sensitivity profile differs from source coverage.')
    return result
