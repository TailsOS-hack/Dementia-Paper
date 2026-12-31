"""WHV-L18. Recount the named regions and scatter native centers onto the model grid."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from cortex import parcels
from cortex.study import brainlat_release as src, center_train as base, cortical_input as source
from cortex.study.prepare import digest, require


NAMES = (('entorhinal cortex', 'inferior temporal gyrus', 'middle temporal gyrus', 'fusiform gyrus'),
         ('cuneus', 'pericalcarine cortex', 'precentral gyrus', 'postcentral gyrus'))


def lookup():
    ids = {v:k for k,v in parcels.LABELS.items()}
    require(len(ids)==68, 'Ambiguous label names')
    return [tuple(ids[f'{side} {r}'] for r in regions for side in ('Left','Right'))
            for regions in NAMES]


def recount(d, parent, record):
    require(d.dtype == np.uint8 and d.shape == parent.shape and d.ndim == 3,
            'Invalid detailed segmentation')
    cort = (parent==3)|(parent==42)
    require(np.array_equal(d[~cort], parent[~cort]), 'Replaced noncortical tissue')
    counts, total, labels = [], [], Counter()
    for side, allowed, title in [(3,101,'Left '),(42,135,'Right ')]:
        active = d[parent==side]
        freq = Counter(active.tolist())
        total.append(len(active))
        freq.pop(side, None)
        require(active.size and all(parcels.LABELS.get(k,'').startswith(title) for k in freq)
                and 2*sum(freq.values()) >= active.size, 'Invalid hemisphere assignment')
        counts.append([freq[k] for k in range(allowed, allowed+34)])
        labels.update(freq)
    sizes = [sum(h) for h in counts]
    a, b = lookup()
    require(all(labels[k] for k in a+b),'Missing named region')
    n = sum(sizes)
    p, q = (sum(labels[k] for k in pool) for pool in (a,b))
    require(record == dict(by_side=sizes, cortex=total, counts=counts, assigned=n,
            selected=p, comparison=q, shares=[p/n,q/n,n/sum(total)]),
            'Recount differs from stored fractions')
    return n


def restore(detail, labels, source_frame, display_frame):
    """Sample only native cortical centers. Original noncortex must stay unchanged."""
    returned = labels.copy()
    matrix = np.linalg.solve(display_frame,source_frame)
    matrix[np.abs(matrix)<1.e-10] = 0
    if detail.shape == labels.shape and np.allclose(matrix,np.eye(4),atol=1.e-6):
        return detail
    xyz = np.array(np.nonzero((labels==3)|(labels==42)))
    coords = np.einsum('ij,jn->in',matrix[:3,:3],xyz)+matrix[:3,3,None]
    returned[tuple(xyz)] = map_coordinates(detail, coords, order=0, mode='grid-constant',
                                            prefilter=False, cval=0)
    return returned


def independent_scatter(where, mapping, axis):
    """Accumulate per-voxel fractions. The original uses separable sparse matrices."""
    where = np.asarray(where, dtype='d')
    mid = np.einsum('nj,ij->ni',where,mapping[:3,:3])+mapping[:3,3]
    out = np.zeros(64**3,'d')
    if axis:
        width = np.abs(mapping[:3,:3]).max(axis=1)
        require(np.all((width>0)&(width<1)), 'Unexpected reduction ratio')
        low = mid-width/2
        first = np.floor(low+.5).astype(int)
        weight = np.minimum(1.,(first+.5-low)/width)
    for delta in product((0,1),repeat=3):
        if axis:
            cells = first+delta
            mass = np.prod(np.where(np.asarray(delta),1.-weight,weight),axis=1)
        else:
            offset = np.einsum('ij,j->i',mapping[:3,:3],np.asarray(delta)*.5-.25)
            cells = np.floor(mid+offset+.5).astype(int)
            mass = np.full(len(mid),1./8)
        require(np.all((cells>=0)&(cells<64)), 'Outside model domain')
        flat = cells[:,0]*4096+cells[:,1]*64+cells[:,2]
        out += np.bincount(flat,weights=mass,minlength=len(out))
    require(np.isclose(out.sum(),len(where),rtol=1.e-10),'Lost native volume')
    return out.reshape(64,64,64)


def check(arrays, pair, grid, cortex, entry):
    detail, field = arrays
    native, affine, display, frame, axis = pair
    recount(detail, display, entry['display'])
    returned = restore(detail, native, affine, frame)
    n = recount(returned, native, entry['native'])
    mask = np.isin(returned, lookup()[0])
    points = np.column_stack(np.nonzero(mask))
    ratio = independent_scatter(points,np.linalg.solve(grid,affine),axis)
    expected = ratio*(field.size/n)
    err = float(np.abs(field-expected).max())
    require(np.allclose(field,expected,atol=2.e-6,rtol=2.e-6) and
            np.all(field[cortex==0]==0), 'Temporal grid mismatch')
    return err


def audit(root):
    folder = root/source.INPUT
    index = digest(folder/'index.json')
    code = digest(Path(__file__))
    rows, entries = source.verify(root)
    checked, receipts, stamps = source.sources(root)
    require(checked == rows,'Different quarantine')
    counts, errors = Counter(), []
    for i,(row,item,r,s) in enumerate(zip(rows, entries, receipts, stamps, strict=True)):
        if not row['accepted']:
            require(item['reason']=='upstream' and 'tensor' not in row, 'Unexpected input')
            counts['unavailable'] += 1
        elif item['reason']:
            a,b,c = source.extract(root, row, r, s)
            require((a,b,c)==(item['reason'],None,None), 'Failure did not repeat')
            counts['withheld'] += 1
        else:
            pair = source.space.pair(root,row,r,s)
            e,arrays = source.read_one(folder,row,item['method'],True)
            require(e == item,'Different input record')
            err = check(arrays,pair,np.asarray(row['grid']),base.tensor(root,row)[2],item['data'])
            counts['checked'] += 1
            errors.append(err)
            del pair, arrays
        if (i+1)%20 == 0:
            print('L18 · separate cortical recount',i+1,'of',len(rows),flush=True)
    require(index == digest(folder/'index.json') and source.verify(root) == (rows, entries)
            and digest(Path(__file__))==code and sum(counts.values())==len(rows) and errors,
            'Source changed or incomplete review')
    report = dict(method=code, source=index, counts=dict(counts), maximum=max(errors))
    src.store(folder.parent/'input-check.json',src.packed(report))
    print('L18 · checks complete', dict(counts), 'max absolute grid error', max(errors))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    audit(cli.parse_args().root)
