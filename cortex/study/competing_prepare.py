"""WHV-L15. Apply the original full-volume checks to a separate source group."""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import time

import numpy as np

from cortex import anatomy, geometry, scan
from cortex.study import (brainlat_prepare as prep, competing_release as group,
                          harmony_prepare, overlap)
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


OUT = 'competing-volumes'


def signature(root):
    return dict(version='WHV-L15', source=digest(root/group.OUTPUT/'audit.json'),
                atlas=anatomy.MODEL_DIGEST, method=digest(Path(__file__)),
                libraries={m.__name__: digest(Path(m.__file__)) for m in
                           (anatomy, geometry, scan, prep, group, harmony_prepare, overlap)})


def inputs(root):
    links = group.validate(root)
    # A cross-source match requires review before using any model.
    require(not any(s['previous'] for _, s in links), 'Review earlier image match before processing')
    return [dict(index=r['index'], center=r['center'], issues=s['issues'], digest=s['digest'],
                 pixel=s.get('pixel'), receipt=s['receipt']) for r, s in links]


def prepare_one(root, origin):
    if origin['issues']:
        return None, dict(accepted=False, stage='intake', failure=origin['issues'][0])
    f = root/group.OUTPUT/'images'/f"{origin['index']:04}.nii"
    require(not f.is_symlink() and digest(f) == origin['digest'] and
            overlap.pixel(f) == origin['pixel'], 'Unverified source image')
    im = group.audit.verify_header(f)
    frame = group.audit.frame(im)
    require(all(frame[k] for k in ('axes', 'mm', 'spacing')), 'Changed geometry')
    raw, affine = harmony_prepare.volume(f)
    try:
        structures, case = scan.analyze(raw, affine)
    except ValueError as exc:
        return None, dict(accepted=False, stage='anatomy', failure=str(exc)[:180])
    require(raw.shape == structures.original_labels.shape and
            case.coverage['acquired'] == im.shape[2], 'Lost source plane')
    evidence = prep.describe(case.features, structures.original_labels, affine,
                             case.projector.grid, case.coverage, case.metrics)
    return case.features, dict(accepted=True, **evidence)


def cache_one(out, i, origin, x, result):
    require(i == origin['index'] and result['accepted'] is (x is not None),
            'Changed order or disposition')
    row = dict(i=i, origin=origin, **result)
    if x is not None:
        require(x.shape == (10, 64, 64, 64) and x.dtype == np.float32 and
                np.isfinite(x).all(), 'Invalid input tensor')
        buf = io.BytesIO()
        np.save(buf, x, allow_pickle=False)
        target = out/f'{i:03}.npy'
        store(target, buf.getvalue())
        row['tensor'] = digest(target)
    prep.check(out, i, origin, row)
    store(out/f'{i:03}.json', packed(row))


def tensor(root, row):
    require(row['accepted'], 'No accepted image')
    f = root/OUT/f"{row['i']:03}.npy"
    require(not f.is_symlink() and f.stat().st_size < 11_000_000 and
            digest(f) == row['tensor'], 'Invalid cached image')
    x = np.load(f, allow_pickle=False)
    require(x.shape == (10, 64, 64, 64) and x.dtype == np.float32 and
            np.isfinite(x).all(), 'Malformed tensor')
    return x


def records(root, build=False):
    origins = inputs(root)
    out = root/OUT
    require(not out.is_symlink(), 'Linked volume store')
    sig = signature(root)
    if build:
        private(out)
        store(out/'method.json', packed(sig))
    require(not (out/'method.json').is_symlink() and read(out/'method.json') == sig,
            'Preparation signature changed')
    rows = []
    files = {'method.json', 'index.json'}
    for i, origin in enumerate(origins):
        path = out/f'{i:03}.json'
        require(not path.is_symlink(), 'Linked checkpoint')
        if build and not path.exists():
            started = time.monotonic()
            cache_one(out, i, origin, *prepare_one(root, origin))
            print('L15 · volumes', i+1, 'of', group.TOTAL, '·',
                  round(time.monotonic()-started, 1), 's', flush=True)
        row = read(path)
        prep.check(out, i, origin, row)
        require(type(row['accepted']) is bool and 'y' not in row and 'y' not in row['origin'],
                'Unexpected prediction target')
        rows.append(row)
        files.add(path.name)
        if row['accepted']:
            files.add(f'{i:03}.npy')
    result = dict(method=sig, records=rows)
    if build:
        store(out/'index.json', packed(result))
    require(files == {p.name for p in out.iterdir()} and
            not (out/'index.json').is_symlink() and read(out/'index.json') == result,
            'Incomplete or changed prepared roster')
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--prepare', action='store_true')
    args = cli.parse_args()
    complete = records(args.root, args.prepare)
    print('Checked all', len(complete), 'records. No classification.')
