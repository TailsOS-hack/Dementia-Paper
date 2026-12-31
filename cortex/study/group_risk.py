"""WHV-L16. Adaptive per-source and class weight updates, on training data only."""
from __future__ import annotations

import numpy as np

from cortex.study import center_sampling as sampling
from cortex.study.prepare import require


def layout(center, y, baseline):
    """Return an integer cell position per training sample, then the initial mass."""
    n = len(y)
    require(n >= 2 and y.shape == center.shape == baseline.shape == (n,) and
            set(center) <= set(sampling.GROUPS) and set(y) == {0, 1} and
            np.isfinite(baseline).all() and np.all(baseline > 0) and
            abs(baseline.mean()-1) < 1e-10, 'Invalid group membership or weights')
    names = [c for c in sampling.GROUPS if np.any(center == c)]
    cell = np.asarray([2*names.index(c) + int(a) for c, a in zip(center, y, strict=True)])
    mass = np.bincount(cell, weights=baseline, minlength=2*len(names))
    require(mass.min() > 0 and len(mass) == len(names)*2, 'Missing training cell')
    return cell, mass/mass.sum()


def weights(baseline, cell, p, u):
    require(p.shape == u.shape and p.ndim == cell.ndim == 1 and len(cell) > 0 and
            cell.shape == baseline.shape and np.issubdtype(cell.dtype, np.integer) and
            cell.min() == 0 and cell.max() < len(p) and np.isfinite(u).all() and
            abs(p.sum()-1) < 1e-12 and np.all(p > 0) and np.all(baseline > 0),
            'Invalid weights or multiplier')
    mass = np.bincount(cell, weights=baseline, minlength=len(p))
    require(np.allclose(mass/mass.sum(), p, rtol=1e-12, atol=0),
            'Prior weights do not match the training cells')
    q = p * np.exp(u-u.max())
    q /= q.sum()
    # Keep the first epoch bitwise identical to the reference implementation.
    w = baseline.copy() if (u == u[0]).all() else baseline * (.5 + .5*(q/p)[cell])
    require(np.isfinite(w).all() and np.all(w >= .5*baseline) and
            abs(w.sum()-baseline.sum()) < 1e-10, 'Weight conservation failure')
    return w, q


def update(logits, labels, baseline, cell, p, u):
    require(logits.shape == baseline.shape == cell.shape == labels.shape and
            np.isfinite(logits).all() and np.array_equal(cell % 2, labels),
            'Invalid logits or label assignment')
    risk = np.logaddexp(0., np.where(labels == 1, -logits.astype('d'), logits.astype('d')))
    risk = (np.bincount(cell, weights=baseline*risk, minlength=len(p)) /
            np.bincount(cell, weights=baseline, minlength=len(p)))
    out = .8*u + .4*(risk-np.sum(p*risk))
    require(np.isfinite(out).all() and np.min(risk) >= 0, 'Nonfinite risk update')
    return risk, out
