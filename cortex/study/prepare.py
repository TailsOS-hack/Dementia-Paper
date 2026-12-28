"""Private historical development pilot only. Never read holdout pixels.

Requires original Besga volumes, the source index and the historical nine-row
per-person manifest. All outputs contain research data and must stay private.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
from cortex.anatomy import segment, MODEL_DIGEST


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_rows(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def development(root):
    historical = read_rows(root / 'clinical_t1_preprocessed_v1/clinical_slices.csv')
    besga = root / 'besga_zenodo_3935636'
    original = read_rows(besga / 'cohort_manifest_pending.csv')
    source = {r['patient_id']: r for r in original}
    require(len(source) == len(original) == 78, 'Wrong release or ambiguous identity')
    people = defaultdict(list)
    groups = {}
    for r in historical:
        if r['cohort'] != 'besga_zenodo_3935636':
            continue
        pid = r['subject_id']
        require(pid in source and Path(pid).name == pid and pid, 'Invalid identifier')
        require(r['group_key'] and groups.setdefault(r['group_key'], pid) == pid,
                'Shared identity across rows')
        people[pid].append(r)
    records = []
    for pid, views in people.items():
        r = views[0]
        require(len(views) == 9 and all(len({v[k] for v in views}) == 1 for k in
                ('group_key', 'diagnosis', 'split', 'age', 'sex')), 'Split conflict')
        expected = {'ea': 'AD', 'crl': 'CN'}.get(source[pid]['source_label'])
        require(expected and expected == r['diagnosis'], 'Invalid source group')
        require(source[pid]['license_or_dua'] == 'CC BY 4.0', 'Unexpected license')
        require(r['split'] in ('train', 'val', 'test'), 'Unknown split')
        if r['split'] == 'test':
            continue
        require(float(source[pid]['age_years']) == float(r['age']), 'Age mismatch')
        records.append((besga / 'acquired/T1_original' / (pid + '.nii.gz'), r))
    require(len(people) == len(groups) == 54, 'Unexpected count')
    require(Counter((r['split'], r['diagnosis']) for _, r in records) ==
            {('train','AD'):21, ('train','CN'):11, ('val','AD'):7, ('val','CN'):4},
            'Unexpected development counts')
    return sorted(records, key=lambda z: (z[1]['split'], z[1]['group_key']))


def canonical(path):
    im = nib.load(path)
    require(len(im.shape) == 3 and np.isfinite(im.affine).all(), 'Invalid geometry')
    require(np.allclose(im.header.get_zooms(), 1, atol=.001), 'Unexpected resolution')
    require(np.allclose(im.get_qform(), im.get_sform(), atol=.02), 'Conflicting frames')
    require(nib.affines.obliquity(im.affine).max() < 1e-4, 'Unexpected obliquity')
    ras = nib.as_closest_canonical(im, enforce_diag=True)
    vol = np.ascontiguousarray(ras.get_fdata(dtype=np.float32).transpose(2, 1, 0))
    require(np.isfinite(vol).all() and vol.ndim == 3, 'Nonfinite pixels')
    return vol


def as_byte(vol):
    lo, hi = np.percentile(vol, [0.2, 99.9])
    require(np.isfinite([lo, hi]).all() and hi > lo, 'Unusable intensity range')
    return np.rint(np.clip((vol - lo) * (255.0 / (hi - lo)), 0, 255)).astype('u1')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(root, out):
    require(not out.resolve().is_relative_to(Path(__file__).resolve().parents[2]),
            'Store the private cache outside the source checkout')
    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = development(root)
    unique = set()
    records = []
    for i, (src, r) in enumerate(rows):
        t0 = time.monotonic()
        file_hash = digest(src)
        vol = canonical(src)
        phash = hashlib.sha256(vol).hexdigest()
        require(phash not in unique, 'Duplicate pixel data')
        unique.add(phash)
        record = dict(split=r['split'], y=int(r['diagnosis']=='AD'),
                      age=float(r['age']), code=r['sex'], sha256=file_hash, pixel=phash,
                      atlas=MODEL_DIGEST, shape=vol.shape)
        cache = out / f'case_{i:03}.npz'
        if cache.exists():
            with np.load(cache, allow_pickle=False) as s:
                require(str(s['source']) == file_hash and str(s['atlas']) == MODEL_DIGEST,
                        'Stale cache')
                labels = s['labels']
                require(labels.shape == vol.shape and np.array_equal(s['volume'], vol),
                        'Corrupt cache')
        else:
            labels, _, _ = segment(as_byte(vol), 1.0)
            with cache.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f, volume=vol, labels=labels, source=file_hash, atlas=MODEL_DIGEST)
            cache.with_suffix('.tmp').replace(cache)
        record.update(ml=int((labels > 0).sum()) / 1000, cache=digest(cache))
        records.append(record)
        print(f'Processed {i+1}/{len(rows)} · {time.monotonic()-t0:.1f} s', flush=True)
    (out / 'index.tmp').write_text(json.dumps(records, indent=2))
    (out / 'index.tmp').replace(out / 'index.json')
    print('Completed development set. Intracranial estimate range in mL',
          np.round(np.percentile([r['ml'] for r in records], (0, 50, 100))).tolist())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    main(args.root, args.out)
