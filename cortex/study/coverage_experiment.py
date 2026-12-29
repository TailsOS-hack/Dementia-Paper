"""Private L12 runner. One clean and six simulated preparations per training volume."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime
import scipy

from cortex import anatomy, geometry, scan
from cortex.study import coverage_control as second, coverage_replay as trial, fit, freeze, prepare
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

FOLDER = 'coverage-replay'
PLAN = Path(__file__).resolve().parents[2]/'docs/whole-volume/coverage-replay.md'
MODULES = (anatomy, geometry, scan, prepare, fit, freeze, trial, second)
CONDITIONS = [(None, 'clean')]+[(axis, mode) for axis in range(3) for mode in ('short', 'padded')]


def checksum(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def identity(root):
    source = root/'tensors'
    locked = root/'run'
    item = freeze.verify_lock(source, locked)
    require(item['n']==32 and digest(locked/'lock.json')==(root/'selection.sha256').read_text().strip(),
            'Different original training roster')
    rows = fit.manifest(source)
    kept = sorted([(i, row) for i, row in enumerate(rows) if row['split']=='train'],
                  key=lambda t:t[1]['pixel'])
    require(len(kept)==len({row['pixel'] for _, row in kept})==32 and
            all(row['atlas']==anatomy.MODEL_DIGEST for _,row in kept) and
            digest(anatomy.MODEL)==anatomy.MODEL_DIGEST,'Missing training-only inputs or atlas')
    stamp = dict(study='WHV-L12', plan=digest(PLAN), runner=digest(Path(__file__)),
                 roster=digest(source/'index.json'), locked=digest(locked/'lock.json'),
                 atlas=anatomy.MODEL_DIGEST, versions=[np.__version__,scipy.__version__,onnxruntime.__version__],
                 modules={m.__name__:digest(Path(m.__file__)) for m in MODULES})
    return stamp, kept


def original(root, i, row):
    cache = root/'development'/f'case_{i:03}.npz'
    require(row['split']=='train' and not cache.is_symlink() and digest(cache)==row['cache'],
            'Unrecognized training image')
    with np.load(cache, allow_pickle=False) as data:
        require(str(data['atlas'])==anatomy.MODEL_DIGEST and str(data['source'])==row['sha256'],
                'Changed cache')
        image, tissue = data['volume'], data['labels']
    require(image.dtype==np.float32 and tissue.dtype==np.uint8 and
            image.shape==tissue.shape==tuple(row['shape']) and trial.fingerprint(image)==row['pixel']
            and set(np.unique(tissue))<=set(anatomy.LABELS), 'Inconsistent source')
    with fit.load_array(root/'tensors',i,row) as tensor:
        x = tensor['x']
        require(str(tensor['source'])==row['cache'] and str(tensor['version'])==digest(Path(geometry.__file__))
                and x.shape==(10,64,64,64) and np.isfinite(x).all(), 'Incorrect stored features')
    return image, tissue, x


def key_for(stamp, rank, row, axis, mode):
    return dict(method=checksum(stamp), rank=rank, cache=row['cache'], tensor=row['tensor'],
                axis=axis, mode=mode)


def inspect(raw, tissue, rank, axis, mode):
    image, frame, old, keep, details = trial.scenario(raw, tissue, rank, axis, mode)
    region, direction = second.inspect_design(raw, tissue, rank, image, frame, old, details, axis, mode)
    require(np.array_equal(image[region], image[keep]) and np.array_equal(old[keep], old[region]),
            'Coordinate selection disagreement')
    return image, frame, old, keep, details, region, direction


def step(raw, tissue, x, rank, axis, mode):
    image, frame, old, keep, details, region, direction = inspect(raw, tissue, rank, axis, mode)
    before = trial.fingerprint(image)
    observation, labels = trial.process(image, frame, old, keep, details, x if axis is None else None)
    audit = second.audit(image, old, labels, region, direction, observation)
    require(before==trial.fingerprint(image), 'Mutation of the test volume')
    return dict(geometry=details, shape=list(image.shape), input=before,
                retained=trial.fingerprint(image[region]), output=observation, proof=audit)


def load(path, key):
    require(path.is_file() and not path.is_symlink(), 'Invalid experiment receipt')
    record = read(path)
    require(record['key']==key and record['checksum']==checksum(dict(key=key, data=record['data'])),
            'Stale or damaged result')
    return record['data']


def entry(folder, rank, j):
    return folder/f'{rank:02}_{j}.json'


def run(root):
    folder = root/FOLDER
    private(folder)
    stamp, rows = identity(root)
    where = folder/'method.json'
    if where.exists():
        require(not where.is_symlink() and read(where)==stamp, 'Method mismatch')
    else:
        require(not any(folder.iterdir()), 'Unverified earlier files')
        write_json(where, stamp)
    links = {}
    for rank, (i, row) in enumerate(rows):
        raw, tissue, x = original(root, i, row)
        for j, (axis, mode) in enumerate(CONDITIONS):
            item = entry(folder, rank, j)
            key = key_for(stamp, rank, row, axis, mode)
            if not item.exists():
                require(not item.is_symlink(), 'Untrusted result destination')
                start = time.monotonic()
                fields = dict(key=key, data=step(raw, tissue, x, rank, axis, mode))
                write_json(item, dict(**fields, checksum=checksum(fields)))
                print('L12 · preparations', len(links)+1, 'of 224 ·', round(time.monotonic()-start,1),
                      's', flush=True)
            load(item, key)
            links[item.name] = digest(item)
        require(trial.fingerprint(raw)==row['pixel'], 'Source mutated')
    require(len(links)==224 and identity(root)[0]==stamp,'Different end state')
    write_json(folder/'complete.json', dict(method=digest(where), files=links))
    print('Prepared and checked 32 clean images and 96 paired challenges.')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    run(cli.parse_args().root)
