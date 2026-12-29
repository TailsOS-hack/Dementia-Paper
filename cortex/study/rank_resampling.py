"""WHV-L14. Pairwise ranking endpoints under incomplete scoring and resampling."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import lcm, sqrt
import numpy as np
from scipy.sparse import csr_matrix

from cortex.study import center_statistics as stats
from cortex.study.prepare import require


@dataclass(frozen=True)
class Draws:
    """Numerators count twice the credit difference. Entry 0 is the original sample."""
    pairs: int
    available: np.ndarray
    observed: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    low_var: Fraction
    high_var: Fraction


def variance(twice):
    """Exact variance of a mean over all empirical two-sample bootstrap draws."""
    v = np.asarray(twice)
    require(v.ndim == 2 and v.size > 0 and v.dtype.kind == 'i' and
            np.all((v >= -2) & (v <= 2)), 'Invalid twice-credit table')
    m, n = v.shape
    cells = m * n
    total = int(v.sum())
    # Express the row and column effects and residual with denominator 2*m*n.
    r = [m * int(a) - total for a in v.sum(axis=1)]
    c = [n * int(b) - total for b in v.sum(axis=0)]
    remainder = sum((cells * int(v[i, j]) - total - x - y)**2
                    for i, x in enumerate(r) for j, y in enumerate(c))
    row = Fraction(sum(a*a for a in r), m*m)
    col = Fraction(sum(b*b for b in c), n*n)
    return (row + col + Fraction(remainder, cells*cells)) / (4*cells*cells)


def credit(z, cases, controls):
    a, b = z[cases, None], z[None, controls]
    return 2 * np.greater(a, b).astype(np.int32) + np.equal(a, b)


def paired(labels, first, second, multiplicities):
    y = np.asarray(labels)
    a, b = np.asarray(first, 'd'), np.asarray(second, 'd')
    w = np.asarray(multiplicities)
    require(y.ndim == 1 and 2 <= len(y) < 30000 and set(y) == {0, 1} and
            y.shape == a.shape == b.shape and not np.isinf(a).any() and
            not np.isinf(b).any() and np.array_equal(np.isnan(a), np.isnan(b)),
            'Incompatible vectors of paired scores')
    require(w.ndim == 2 and w.shape[1] == len(y) and w.shape[0] >= 3 and
            w.dtype.kind in 'iu' and np.all(w[0] == 1) and
            (w >= 0).all() and (w <= len(y)).all(), 'Unpaired resampling counts')
    ix, jx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    p, q = w[:, ix].astype(np.int64), w[:, jx].astype(np.int64)
    require(np.all(p.sum(1) == len(ix)) and np.all(q.sum(1) == len(jx)),
            'A resample changed the class size')
    n = len(ix) * len(jx)
    ok = np.isfinite(a)
    seen = ok[ix, None] & ok[None, jx]
    observed = credit(a, ix, jx) - credit(b, ix, jx)
    require(np.all(observed[~seen] == 0), 'Invalid missing comparison')
    total = np.sum((csr_matrix(observed) @ q.T).T * p, axis=1)
    available = p[:, ok[ix]].sum(1) * q[:, ok[jx]].sum(1)
    require(np.all(np.abs(total) <= 2*available) and np.all(available <= n),
            'Invalid paired win counts')
    distance = 2*(n - available)
    return Draws(n, available, total, total-distance, total+distance,
                 variance(np.where(seen, observed, -2)), variance(np.where(seen, observed, 2)))


def aggregate(group_draws):
    """Weight sources equally. Never average across a changing set of sources."""
    v = list(group_draws)
    require(v and all(isinstance(t, Draws) and type(t.pairs) is int and t.pairs > 0 for t in v),
            'Incomplete ranking aggregates')
    shape = v[0].lower.shape
    d = lcm(*(t.pairs for t in v))
    scale = 2*d*len(v)
    require(len(shape) == 1 and shape[0] >= 3 and scale <= np.iinfo(np.int64).max,
            'Excessive common denominator or invalid draws')
    lo = np.zeros(shape, np.int64)
    hi = np.zeros(shape, np.int64)
    point = np.zeros(shape)
    for t in v:
        require(all(x.shape == shape and x.dtype.kind == 'i'
                    for x in (t.observed, t.available, t.lower, t.upper)) and
                (t.available >= 0).all() and (t.available <= t.pairs).all() and
                np.all(np.abs(t.observed) <= 2*t.available) and
                np.all(t.observed-t.lower == 2*(t.pairs-t.available)) and
                np.all(t.upper-t.observed == 2*(t.pairs-t.available)) and
                min(t.low_var, t.high_var) >= 0, 'Mismatched resampling endpoints')
        lo += t.lower * (d//t.pairs)
        hi += t.upper * (d//t.pairs)
        point += np.divide(t.observed, 2*t.available, out=np.full(shape, np.nan),
                           where=t.available > 0) / len(v)
    require(np.all((lo <= hi) & (-scale <= lo) & (hi <= scale)), 'Rank range invalid')
    data = {}
    for name, values, var in [('observed', point, None),
                              ('lower', lo/scale, sum(t.low_var for t in v)/len(v)**2),
                              ('upper', hi/scale, sum(t.high_var for t in v)/len(v)**2)]:
        result = stats.summary(values)
        sample = values[1:][np.isfinite(values[1:])]
        data[name] = dict(estimate=result['estimate'], interval=result['ci'], valid=result['valid'],
                          sd=float(sample.std()) if len(sample) > 1 else None,
                          exact_sd=sqrt(var) if var is not None else None)
    positive = int((lo[1:] > 0).sum())
    negative = int((hi[1:] < 0).sum())
    ambiguous = int(((lo[1:] <= 0) & (hi[1:] >= 0)).sum())
    require(positive + negative + ambiguous == shape[0] - 1, 'Draw accounting failed')
    return dict(metrics=data, positive=positive, negative=negative, spans_zero=ambiguous,
                draws=shape[0]-1)
