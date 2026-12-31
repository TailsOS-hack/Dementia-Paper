"""Private same-day T1 and T2 transforms, fitted separately from all labels."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from cortex import geometry
from cortex.study import paired_masks as masks, paired_rigid as solve, paired_release as release
from cortex.study import prepare
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def fixed(image, frame):
    grid, m = geometry.display_grid(image, frame)
    display = prepare.as_byte(grid)
    center = geometry.apply(m, (np.asarray(display.shape) - 1.) / 2.)
    meta = dict(frame=m.tolist(), shape=list(display.shape), center=center.tolist())
    return solve.image(display, m), meta


def supplied(src, known, name):
    require(name in known and Path(name).name == name, 'Unknown reference')
    p = src / name
    require(p.is_file() and not p.is_symlink() and digest(p) == known[name]['file_sha256'],
            'Changed reference bytes')
    return p


def reference(src, known, i):
    require(i in release.INDICES, 'Unknown reference')
    p = supplied(src, known, f'ref-{i:02}.nii')
    im = nib.load(p)
    m = masks.frame(im)
    pixels = im.get_fdata(dtype=np.float32, caching='unchanged').transpose(2, 1, 0)
    require(np.isfinite(pixels).all(), 'Nonfinite high-field image')
    error = masks.confirm(p, pixels, m)
    meta = dict(frame=m.tolist(), shape=list(pixels.shape), gap=error)
    return solve.image(pixels, m), meta


def provenance(src, receipt):
    return dict(protocol=digest(masks.SPEC), version='WHV-V3', inputs=receipt,
                reference=digest(src / 'manual-verified.json'),
                intensity=digest(Path(solve.__file__)), processing=digest(Path(__file__)),
                seeds=[26075713 + 2*j for j in range(len(masks.SCHEDULE))],
                threads=1, itk=sitk.Version_VersionString())


def folder(root):
    d = root / 'paired-alignment'
    private(d)
    require(not d.is_symlink() and d.stat().st_mode & 0o077 == 0, 'Private results required')
    return d


def check_frame(meta):
    shape = np.asarray(meta['shape'])
    require(shape.shape == (3,) and np.issubdtype(shape.dtype, np.integer)
            and min(shape) >= 8 and max(shape) <= 1024, 'Invalid image shape')
    matrix = np.asarray(meta['frame'], dtype=float)
    geometry.verify(matrix)
    return geometry.apply(matrix, (shape - 1.) / 2.)


def validate(item, method, name, seed):
    require(item['method'] == method and item['key'] == name, 'Mispaired pose')
    if item.get('failure') is not None:
        require(item['failure'] in ('display', 'reference')
                and set(item) == {'method', 'key', 'failure'}, 'Unexplained input failure')
        return
    c = check_frame(item['display'])
    check_frame(item['target'])
    require(np.allclose(c, item['display']['center'], atol=1.e-7, rtol=0)
            and 0 <= item['target']['gap'] <= .02, 'Invalid reference or center')
    fits = []
    for j, which in enumerate(('forward', 'reverse')):
        record = item[which]
        if record is not None:
            require(record['seed'] == seed + j and 0 < record['points'] and
                    np.isfinite(record['metric']) and abs(record['metric']) < 1.e6,
                    'Invalid registration receipt')
            fits.append(solve.rigid(np.asarray(record['matrix'])))
    expected = (solve.cycle(*fits, c) if len(fits) == 2
                else dict(center=None, maximum=None, flagged=True))
    require(expected == item['cycle'], 'Incorrect consistency check')


def ledger(dest, method, seeds):
    rows, receipts = {}, {}
    for j, key in enumerate(masks.SCHEDULE):
        name = masks.key(*key)
        path = dest / (name + '.json')
        item = read(path)
        validate(item, method, name, seeds[j])
        receipts[name] = digest(path)
        rows[key] = item
    return rows, dict(method=method, records=receipts)


def align(root):
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    src, _, receipt, meta = masks.verified(root)
    known = release.read_inventory(src, 'manual')
    d = folder(root)
    signature = provenance(src, receipt)
    method = masks.lock(d / 'method.json', signature)
    previous = None
    target = None
    for j, (i, field) in enumerate(masks.SCHEDULE):
        name = masks.key(i, field)
        record = d / (name + '.json')
        seed = signature['seeds'][j]
        if record.exists():
            validate(read(record), method, name, seed)
            continue
        start = time.monotonic()
        if i != previous:
            previous = i
            target = None
            try:
                target, desc = reference(src, known, i)
            except (RuntimeError, ValueError):
                # Distinguish a bad transform or failed image from changed bytes.
                supplied(src, known, f'ref-{i:02}.nii')
        result = dict(key=name, method=method)
        if target is None:
            result['failure'] = 'reference'
        else:
            data, frame = masks.checked_input(src, meta, i, field)
            try:
                display, description = fixed(data, frame)
            except (RuntimeError, ValueError):
                result['failure'] = 'display'
            else:
                result.update(display=description, target=desc)
                fitted = solve.pair(display, target, description['center'], seed)
                result.update(fitted)
                del display
            del data
        validate(result, method, name, seed)
        write_json(record, result)
        print(f'Intensity alignment · {j+1}/{len(masks.SCHEDULE)} · {time.monotonic()-start:.1f} s',
              flush=True)
    rows, check = ledger(d, method, signature['seeds'])
    require(provenance(src, masks.verified(root)[2]) == signature, 'Alignment changed')
    masks.lock(d / 'complete.json', check)
    print('Alignment outcomes', len(rows), 'forward estimates',
          sum(item.get('forward') is not None for item in rows.values()))


def verified(root):
    src, _, receipt, _ = masks.verified(root)
    d = folder(root)
    signature = provenance(src, receipt)
    path = d / 'method.json'
    require(read(path) == signature, 'Alignment receipt changed')
    rows, proof = ledger(d, digest(path), signature['seeds'])
    require(read(d / 'complete.json') == proof, 'Alignment record changed')
    return rows, digest(d / 'complete.json')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    align(cli.parse_args().root)
