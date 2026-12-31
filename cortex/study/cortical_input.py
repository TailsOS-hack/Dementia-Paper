"""WHV-L18. Build the matched cortical fields only on cleared development inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
import time

import numpy as np
import scipy

from cortex import anatomy, geometry, parcels
from cortex.study import (brainlat_prepare as prep, brainlat_release as src,
                          center_space as space, center_train as base, quarantine)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import as_byte, digest, require


PLAN = space.PLAN.with_name('cortical-study.md')
FOLDER = 'cortical-study'
INPUT = Path(FOLDER)/'inputs'
TEMPORAL = (5, 6, 8, 14)
OTHER = (4, 20, 21, 23)
CODES = tuple(100+i+34*h for h in (0,1) for i in TEMPORAL)
PARENTS = np.arange(256, dtype='u1')
PARENTS[101:135] = 3
PARENTS[135:169] = 42
SELECTED = np.zeros(256, bool)
SELECTED[list(CODES)] = True
EXPECTED = {
    (ValueError, 'No cortical mask is available.'): 'cortex',
    (ValueError, 'Bilateral cortical labels are needed.'): 'cortex',
    (ValueError, 'The cortical field is too small for parcellation.'): 'extent',
    (ValueError, "The full cortex exceeds the optional model's CPU memory limit."): 'extent',
    (ValueError, 'Insufficient T1 contrast for cortical parcellation.'): 'contrast',
    (RuntimeError, 'Insufficient hemisphere agreement. Use the base segmentation.'): 'hemisphere',
}
REASONS = {*EXPECTED.values(), 'upstream', 'assignment', 'region'}


def method(root):
    import onnxruntime as ort
    require(digest(parcels.MODEL) == parcels.SHA256, 'Cortical model mismatch')
    return dict(study='WHV-L18', protocol=digest(PLAN), model=parcels.SHA256,
                resolution=quarantine.signature(root), inputs=digest(root/prep.INPUT/'index.json'),
                display=digest(root/space.FOLDER/'index.json'), original=space.method(root),
                temporal=list(TEMPORAL), other=list(OTHER), builder=digest(Path(__file__)),
                dependencies={m.__name__: digest(Path(m.__file__)) for m in
                              (geometry, anatomy, parcels, prep, src, base, space, space.native)},
                numpy=np.__version__, scipy=scipy.__version__, runtime=ort.__version__)


def sources(root):
    rows = quarantine.records(root)
    original, receipts, stamps = space.verify(root)
    for i, (row, old) in enumerate(zip(rows, original, strict=True)):
        require(row['i'] == i and (row == old or
                (not row['accepted'] and row['failure'] == quarantine.REASON and
                 'tensor' not in row and old['accepted'])), 'Inconsistent input eligibility')
    return rows, receipts, stamps


def display_image(root, row, pair, stamp):
    native, affine, display, frame, _ = pair
    o = row['origin']
    require(row['accepted'] and not o['issues'], 'Unavailable input')
    if space.prior(row):
        i = o['index']
        info = prep.fit.manifest(root/'tensors')[i]
        f = root/'development'/f'case_{i:03}.npz'
        require(info['split'] == 'train' and info['tensor'] == o['digest'] and
                not f.is_symlink() and digest(f) == info['cache'], 'Changed training case')
        with np.load(f, allow_pickle=False) as z:
            require(str(z['source']) == info['sha256'] and str(z['atlas']) == anatomy.MODEL_DIGEST
                    and np.array_equal(z['labels'], native), 'Different historical labels')
            raw, matrix = z['volume'], np.eye(4)
    else:
        f = root/'bl-development'/'images'/f"{o['index']:04}.nii"
        require(not f.is_symlink() and digest(f) == o['digest'], 'Changed intake image')
        raw, matrix = prep.harmony_prepare.volume(f)
    require(np.array_equal(matrix, affine) and raw.shape == native.shape,
            'Different native coordinates')
    aligned, computed = geometry.display_grid(raw, matrix)
    image = as_byte(aligned)
    require(image.shape == display.shape and np.array_equal(computed, frame) and
            (space.prior(row) or space.native.pixel_hash(image) == stamp['image']),
            'Different display input')
    previous = base.tensor(root, row)
    case = geometry.prepare(raw, native, affine)
    require(np.array_equal(previous, case.features) and
            np.array_equal(case.projector.grid, row['grid']), 'Changed original tensor')
    return image, previous[2].copy()


def run(image, labels):
    try:
        detail, names, _ = parcels.parcellate(image, labels, 1.)
    except (ValueError, RuntimeError) as error:
        reason = EXPECTED.get((type(error), str(error)))
        if reason is None:
            raise
        return None, reason
    require(names == parcels.LABELS, 'Unrecognized cortical labels')
    return detail, None


def measure(detail, labels):
    require(detail.shape == labels.shape and detail.ndim == 3 and
            labels.dtype == detail.dtype == np.uint8 and labels.max() <= 60 and
            np.array_equal(PARENTS[detail], labels), 'Cortical parent disagreement')
    counts = np.bincount(detail.ravel(), minlength=256)
    hist = counts[101:169].reshape(2,34)
    assigned = hist.sum(1)
    total = assigned+counts[[3,42]]
    if (total == 0).any() or (2*assigned < total).any():
        return None, 'assignment'
    if not hist[:, np.asarray(TEMPORAL+OTHER)-1].all():
        return None, 'region'
    temporal = int(hist[:, np.asarray(TEMPORAL)-1].sum())
    other = int(hist[:, np.asarray(OTHER)-1].sum())
    n = int(assigned.sum())
    return dict(by_side=assigned.tolist(), cortex=total.tolist(), counts=hist.tolist(),
                selected=temporal, comparison=other, assigned=n,
                shares=[temporal/n, other/n, n/int(total.sum())]), None


def normalized(mask, projection, cortex, stats):
    require(int(mask.sum()) == stats['selected'] > 0 and stats['assigned'] >= stats['selected'],
            'Different temporal mask size')
    mass = projection.push(mask)
    require(mass.shape == cortex.shape == (64,64,64) and np.all(mass >= 0) and
            np.all(mass <= cortex+1e-6) and np.all(cortex[mass > 0] > 0) and
            np.isclose(mass.sum(dtype='d'), stats['selected']*projection.ratio, rtol=1e-5, atol=0),
            'Incorrect cortical projection')
    field = mass/np.float32(stats['assigned']*projection.ratio/mass.size)
    check_field(field, stats)
    return field


def check_field(field, stats):
    require(field.shape == (64,64,64) and field.dtype == np.float32 and np.all(field >= 0)
            and np.isclose(field.mean(dtype='d'), stats['shares'][0], atol=1e-7, rtol=0)
            and not any(np.any(side[:4]) or np.any(side[-4:]) for side in
                        (np.moveaxis(field, k, 0) for k in range(3))), 'Invalid temporal field')


def extract(root, row, receipt, stamp):
    pair = space.pair(root, row, receipt, stamp)
    native, affine, labels, frame, _ = pair
    image, cortex = display_image(root, row, pair, stamp)
    detail, reason = run(image, labels)
    if reason:
        return reason, None, None
    view, reason = measure(detail, labels)
    if reason:
        return reason, None, None
    returned = geometry.reslice(detail, frame, affine, native.shape, 0)
    stats, reason = measure(returned, native)
    if reason:
        return reason, None, None
    projection = geometry.Projector(native.shape, affine, np.asarray(row['grid']))
    field = normalized(SELECTED[returned], projection, cortex, stats)
    b = BytesIO()
    np.savez_compressed(b, detail=detail, field=field)
    return None, dict(display=view, native=stats), b.getvalue()


def read_one(folder, row, version, get=False):
    f = folder/f"{row['i']:03}.npz"
    log = f.with_suffix('.json')
    require(not log.is_symlink() and not f.is_symlink() and log.is_file(), 'Missing record')
    entry = read(log)
    require(entry['i'] == row['i'] and entry['method'] == version and
            entry['source'] == row.get('tensor') and
            row['accepted'] == (entry['reason'] != 'upstream'), 'Mismatched eligibility')
    if entry['reason'] is not None:
        require(entry['reason'] in REASONS and not f.exists() and entry['file'] is None and
                entry['data'] is None, 'Unexpected field on unavailable image')
        return entry, None
    require(f.is_file() and f.stat().st_size < 90_000_000 and entry['file'] == digest(f),
            'Missing or changed cortical archive')
    if not get:
        return entry, None
    with np.load(f, allow_pickle=False) as z:
        require(z.files == ['detail', 'field'], 'Unexpected cortical array')
        arrays = z['detail'], z['field']
        check_field(arrays[1], entry['data']['native'])
        return entry, arrays


def record(root, row, receipt, stamp, version):
    folder = root/INPUT
    target = folder/f"{row['i']:03}.npz"
    log = target.with_suffix('.json')
    require(not log.is_symlink() and not target.is_symlink(), 'Unexpected destination')
    if not log.exists():
        reason, data, content = ('upstream', None, None)
        if row['accepted']:
            reason, data, content = extract(root, row, receipt, stamp)
        if content is not None:
            src.store(target, content)
        entry = dict(i=row['i'], method=version, source=row.get('tensor'), reason=reason,
                     data=data, file=src.sha(content) if content is not None else None)
        src.store(log, src.packed(entry))
    return read_one(folder, row, version, True)[0]


def summary(items):
    reasons = Counter(v['reason'] for v in items)
    return dict(planned=len(items), supported=reasons.pop(None, 0), failures=dict(reasons))


def verify(root):
    folder = root/INPUT
    stamp = folder/'method.json'
    index = folder/'index.json'
    require(not (root/FOLDER).is_symlink() and not folder.is_symlink() and
            not index.is_symlink() and not stamp.is_symlink() and read(stamp) == method(root),
            'Input method changed')
    version, previous = digest(stamp), read(index)
    rows = quarantine.records(root)
    entries = [read_one(folder, row, version)[0] for row in rows]
    require(previous == dict(method=version, records=entries, summary=summary(entries)) and
            {p.name for p in folder.glob('*.npz')} ==
            {f"{e['i']:03}.npz" for e in entries if e['reason'] is None} and
            {p.name for p in folder.glob('*.json')} ==
            {'index.json', 'method.json', *(f"{e['i']:03}.json" for e in entries)},
            'Cortical index changed')
    return rows, entries


def build(root):
    folder = root/INPUT
    require(not (root/FOLDER).is_symlink() and not folder.is_symlink(), 'Linked output')
    private(folder)
    stamp = folder/'method.json'
    initial = method(root)
    rows, receipts, stamps = sources(root)
    src.store(stamp, src.packed(initial))
    version = digest(stamp)
    items = []
    for i, (row, cert, display) in enumerate(zip(rows, receipts, stamps, strict=True)):
        begin = time.monotonic()
        items.append(record(root, row, cert, display, version))
        print(f'L18 · reviewed {i+1} of {len(rows)} · {time.monotonic()-begin:.1f} s', flush=True)
    require(method(root) == initial and sources(root) == (rows, receipts, stamps),
            'Source changed during cortical processing')
    src.store(folder/'index.json', src.packed(dict(method=version, records=items, summary=summary(items))))
    require(verify(root) == (rows, items), 'Input reload mismatch')
    print('L18 · completion counts', summary(items), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    build(cli.parse_args().root)
