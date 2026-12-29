"""Second calculation of the L12 geometry, edge contacts and label comparisons."""
from __future__ import annotations

import numpy as np
from cortex.study.prepare import require


def inspect_design(original, clean, position, image, matrix, old, details, axis, mode):
    """Compute plane counts one by one, then map the output back to the source."""
    require(details['mode']==mode and image.dtype==original.dtype and
            old.dtype==clean.dtype and image.shape==old.shape, 'Change of image type')
    starts = [0, 0, 0]
    ends = list(original.shape)
    direction = None
    if mode=='clean':
        require(axis is None and set(details)=={'mode'}, 'Bad control information')
    else:
        require(mode in ('padded','short') and axis in (0,1,2), 'Unexpected exposure')
        reverse = (position%2)!=(axis%2)
        direction = 2*axis+int(reverse)
        expected = ('inferior','superior','posterior','anterior','left','right')[direction]
        v = np.moveaxis(clean, axis, 0)
        total = int(np.count_nonzero(v))
        before = count = 0
        for j, plane in enumerate(v[::-1] if reverse else v, 1):
            before = count
            count += int(np.count_nonzero(plane))
            if count*100>=total:
                break
        require(before*100<total<=count*100 and count<total, 'Nonminimal tissue removal')
        require(details==dict(mode=mode, depth=j, axis=axis, high=reverse, face=expected,
                              prior=before, original=total, removed=count), 'Incorrect cut selection')
        if reverse:
            ends[axis] -= j
        else:
            starts[axis] += j
    region = tuple(slice(a,b) for a,b in zip(starts, ends, strict=True))
    offset = starts if mode=='short' else [0]*3
    selection = region if mode=='padded' else np.s_[:, :, :]
    require(np.array_equal(matrix[:3, 3], offset) and np.array_equal(matrix[:, :3], np.eye(4)[:, :3])
            and matrix[3, 3]==1. and np.array_equal(original[region], image[selection])
            and np.array_equal(clean[region], old[selection]), 'Different retained tissue or origin')
    if mode=='padded':
        require(image.shape==original.shape and np.count_nonzero(image)==np.count_nonzero(original[region])
                and np.count_nonzero(old)==np.count_nonzero(clean[region]), 'Invalid zero padding')
    require(not np.shares_memory(image, original) and not np.shares_memory(old, clean),
            'Test data overlap the original')
    return selection, direction


def planes(labels):
    counts = []
    for i in range(3):
        lines = np.moveaxis(labels, i, 0)
        counts += [int((lines[j]>0).sum()) for j in (0,-1)]
    return counts


def border_values(raw, labels):
    values = []
    for i in range(3):
        v, m = (np.moveaxis(a, i, 0) for a in (raw, labels))
        for reverse in (False, True):
            pixels = v[::-1] if reverse else v
            edges = m[::-1] if reverse else m
            for k, t in enumerate(pixels):
                if not (t==t[0, 0]).all():
                    first = len(v)-1-k if reverse else k
                    q = [int((f!=0).sum()) for f in edges[k:k+3]]
                    values.append(dict(first=first, areas=q))
                    break
            else:
                values.append(None)
    return values


def cross_table(old, actual, region):
    """Sparse class confusion histogram on the retained region."""
    kept = old[region]
    other = actual[region]
    hist = np.zeros(65536, dtype=np.int64)
    for a, b in zip(kept, other, strict=True):
        code = a.ravel().astype(np.int32)*256+b.ravel()
        partial = np.bincount(code)
        hist[:len(partial)] += partial
    require(hist.sum()==kept.size and kept.size>0,'Missing tissue comparison')
    return {str(i):int(hist[i]) for i in np.flatnonzero(hist)}


def reconstruct(histogram):
    n = sum(v for k,v in histogram.items() if int(k)>=256)
    m = sum(v for k,v in histogram.items() if int(k)%256)
    match = sum(v for k,v in histogram.items() if int(k)>0 and int(k)%257==0)
    union = sum(v for k,v in histogram.items() if int(k)!=0)
    together = n+m-union
    require(0<=match<=together<=min(n,m) and n>0 and union>=n, 'Impossible cell totals')
    return dict(kept=n, estimated=m, overlap=together, identical=match,
                dice=2*together/(n+m), agreement=match/union, volume_change=(m-n)/n)


def audit(image, old, actual, region, direction, row):
    require((actual is None)==(row['metrics'] is None), 'Unexplained segmentation')
    fixed = planes(old)
    info = dict(fixed=fixed, fixed_warning=any(v>=180 for v in fixed))
    if actual is None:
        require(row['outcome'] not in ('prepared', 'margin'), 'Missing field')
        return info
    require(actual.dtype==np.uint8 and actual.shape==image.shape,'Changed output coordinates')
    areas = planes(actual)
    edges = border_values(image, actual)
    extra = int((actual>0).sum()-(actual[region]>0).sum())
    cut = None if direction is None else planes(actual[region])[direction]
    histogram = cross_table(old, actual, region)
    new = None if None in edges else max(v for edge in edges for v in edge['areas'])>=180
    measures = dict(current=areas, alert=any(v>=180 for v in areas), border=edges, candidate=new,
                    at_cut=cut, padding=extra, **reconstruct(histogram))
    require(measures==row['metrics'], 'Tissue or contact calculation disagrees')
    return dict(**info, histogram=histogram, inspected=int(np.prod(old[region].shape)))
