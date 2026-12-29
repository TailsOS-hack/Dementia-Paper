"""Reconstruct the historical development split from the provider release.

No network calls. No private manifest required. Never extract, open or decode a
held-out MRI member. Full archive mode checks the entire compressed container.
Keep both source and destination in authorized private storage.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
from zipfile import ZipFile
import zlib

import numpy as np

from cortex.study import prepare
from cortex.study.prepare import require

# The MD5 values are Zenodo's whole-file transport checksums. The other
# digest pins the last 64 KiB containing the original ZIP64 directory.
CLINICAL_MD5 = 'bd3be66784774b6d1b3abb61dbee5dc2'
T1_MD5 = 'eb5e39011f533a1a06966beb8379db7c'
T1_SIZE = 5280797009
TAIL_SIZE = 65536
TAIL_SHA256 = '87cc747cd250ace8f5943fd3fb05fea85715644b71a762dc966c7ad7507aadf9'
CLINICAL = 'clinical_data_id_age_gender.csv'
SOURCE_COUNTS = Counter(ea=35, crl=19, tb=24)
HERE = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Subject:
    key: str
    y: int
    age: float
    code: str
    split: str

    @property
    def member(self):
        return 'T1_original/' + self.key + '.nii.gz'


def release_split(rows):
    """Recreate the 2026 historical class-wise shuffle, without prior images."""
    table = {}
    by_label = {label: [] for label in SOURCE_COUNTS}
    for row in rows:
        label, identifier, age, code = (row[k].strip() for k in ('Subject', 'id', 'Age', 'gender'))
        require(label in by_label and re.fullmatch('[0-9]+', identifier),
                'Invalid clinical identifier')
        key = label + '_' + identifier
        require(key not in table and code in {'1', '2'} and 18 <= float(age) <= 120,
                'Invalid or repeated clinical record')
        table[key] = (label, float(age), code)
        by_label[label].append(key)
    require(Counter(r[0] for r in table.values()) == SOURCE_COUNTS, 'Unexpected clinical groups')
    included = []
    for label, seed in (('ea', 1730), ('crl', 1731)):
        keys = sorted(by_label[label])
        random.Random(seed).shuffle(keys)
        train = math.floor(.6 * len(keys))
        validation = round(.2 * len(keys))
        for j, key in enumerate(keys[:train + validation]):
            _, age, code = table[key]
            included.append(Subject(key, int(label == 'ea'), age, code,
                                    'train' if j < train else 'val'))
    counts = Counter((r.split, r.y) for r in included)
    require(counts == {('train', 1): 21, ('train', 0): 11,
                       ('val', 1): 7, ('val', 0): 4}, 'Split size changed')
    return sorted(included, key=lambda r: (r.split, r.key)), set(table)


def verify_md5(stream, expected):
    stream.seek(0)
    md5 = hashlib.md5(usedforsecurity=False)
    for chunk in iter(lambda: stream.read(2 ** 20), b''):
        md5.update(chunk)
    require(md5.hexdigest() == expected, 'Zenodo file checksum mismatch')
    stream.seek(0)


def read_clinical(path):
    with path.open('rb') as stream:
        verify_md5(stream, CLINICAL_MD5)
        with ZipFile(stream) as archive:
            require(archive.namelist().count(CLINICAL) == 1, 'Missing or ambiguous clinical file')
            data = archive.read(CLINICAL).decode('utf-8-sig')
    return release_split(csv.DictReader(io.StringIO(data)))


@contextmanager
def inventory(index, full):
    """Yield the published central directory. Never read past a partial source."""
    if full:
        with index.open('rb') as stream:
            require(os.fstat(stream.fileno()).st_size == T1_SIZE, 'Wrong full archive size')
            verify_md5(stream, T1_MD5)
            stream.seek(-TAIL_SIZE, os.SEEK_END)
            require(hashlib.sha256(stream.read()).hexdigest() == TAIL_SHA256,
                    'Unexpected full directory')
            with ZipFile(stream) as archive:
                yield archive
    else:
        with index.open('rb') as stream:
            data = stream.read(TAIL_SIZE + 1)
        require(len(data) == TAIL_SIZE and hashlib.sha256(data).hexdigest() == TAIL_SHA256,
                'Wrong directory range or content')
        # ZIP64 readers expect absolute offsets. Only the tail is present.
        with tempfile.TemporaryFile() as sparse:
            sparse.seek(T1_SIZE - TAIL_SIZE)
            sparse.write(data)
            with ZipFile(sparse) as archive:
                require(archive.start_dir >= T1_SIZE - TAIL_SIZE, 'Incomplete directory')
                yield archive


def check_names(archive, all_keys):
    names = [n for n in archive.namelist()
             if n.startswith('T1_original/') and n.endswith('.nii.gz')]
    require(len(names) == len(set(names)) and
            set(names) == {'T1_original/' + k + '.nii.gz' for k in all_keys},
            'Clinical and image directories do not agree')


def checked_bytes(archive, person, originals):
    """Read the selected member only, or check its already extracted bytes."""
    item = archive.getinfo(person.member)
    require(0 < item.file_size <= 16 * 1024 ** 2, 'Unexpected member size')
    if originals is None:
        data = archive.read(item)
    else:
        path = originals / (person.key + '.nii.gz')
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == item.file_size,
                'Missing original or wrong length')
        data = path.read_bytes()
    require(len(data) == item.file_size and zlib.crc32(data) == item.CRC,
            'Original member failed ZIP integrity check')
    return data


def source_record(person, data, scratch):
    temp = scratch / 'input.nii.gz'
    temp.write_bytes(data)
    image = prepare.canonical(temp)
    require(image.shape in ((160, 256, 192), (176, 256, 192)), 'Unexpected image shape')
    info = dict(split=person.split, y=person.y, age=person.age, code=person.code,
                sha256=hashlib.sha256(data).hexdigest(), pixel=hashlib.sha256(image).hexdigest(),
                atlas=prepare.MODEL_DIGEST, shape=list(image.shape))
    return info, image


def process_cache(dest, record, image, verify, expected=None):
    """Use the same cache format as the original preparation implementation."""
    if verify:
        require(all(expected.get(k) == v for k, v in record.items()),
                'Source, demographic, split or order mismatch')
        require(dest.is_file() and not dest.is_symlink() and
                prepare.digest(dest) == expected.get('cache'), 'Development cache changed')
        with np.load(dest, allow_pickle=False) as data:
            labels = data['labels']
            require(str(data['source']) == record['sha256'] and str(data['atlas']) == record['atlas']
                    and np.array_equal(image, data['volume']), 'Cached original mismatch')
    else:
        labels, _, _ = prepare.segment(prepare.as_byte(image), 1.0)
        with dest.open('xb') as f:
            np.savez_compressed(f, volume=image, labels=labels, source=record['sha256'],
                                atlas=record['atlas'])
    require(labels.shape == image.shape, 'Wrong segmentation size')
    record.update(ml=int((labels > 0).sum()) / 1000, cache=prepare.digest(dest))
    if verify:
        require(expected == record, 'Unexpected cache metadata')


def run(clinical, index, originals, development, verify):
    os.umask(0o077)
    for path in (clinical, index, originals, development):
        require(path is None or not path.resolve().is_relative_to(HERE),
                'Use protected storage outside the source checkout')
    sample, keys = read_clinical(clinical)
    if verify:
        records = json.loads((development / 'index.json').read_text())
        require(len(records) == len(sample), 'Wrong number of cached inputs')
    else:
        development.mkdir(mode=0o700, parents=True, exist_ok=False)
        records = [None] * len(sample)
    seen = set()
    result = []
    with inventory(index, originals is None) as archive:
        check_names(archive, keys)
        with tempfile.TemporaryDirectory(dir=development.parent) as scratch:
            for i, person in enumerate(sample):
                data = checked_bytes(archive, person, originals)
                row, image = source_record(person, data, Path(scratch))
                require(row['pixel'] not in seen, 'Duplicate image')
                seen.add(row['pixel'])
                dest = development / f'case_{i:03}.npz'
                process_cache(dest, row, image, verify, records[i])
                result.append(row)
    if not verify:
        with (development / 'index.json').open('x') as out:
            out.write(json.dumps(result, indent=2))
    return dict(originals=len(result), train=sum(r['split'] == 'train' for r in result),
                validation=sum(r['split'] == 'val' for r in result),
                full_image_archive_checked=originals is None, existing_cache_verified=verify)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clinical', type=Path, help='Original Clinical_data.zip')
    parser.add_argument('index', type=Path,
                        help='Complete T1_preprocessed.zip or verified 64 KiB directory tail')
    parser.add_argument('--originals', type=Path, help='Extracted T1_original directory, tail mode only')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--verify', type=Path, help='Existing development cache')
    action.add_argument('--prepare', type=Path, help='New protected development directory')
    args = parser.parse_args()
    print(json.dumps(run(args.clinical, args.index, args.originals, args.verify or args.prepare,
                         args.verify is not None), sort_keys=True))
