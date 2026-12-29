"""WHV-V3. Private, offline intake for the licensed paired 3 T / 7 T study.

No account, network request, diagnostic label, clinical inference or figure.
Use only under the conditions in docs/whole-volume/paired-anatomy.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile
import zlib

from cortex.study.cache import private, write_json
from cortex.study.prepare import digest, require

FIELDS = ('3t', '7t')
INDICES = tuple(range(1, 21))
RELEASE = '10.25452/figshare.plus.26075713.v1'
# Version 1. Byte counts and provider MD5 values are archive integrity checks.
# The final column pins an inventory of the selected entries, without exposing
# per-record checksums. It binds names, uncompressed sizes and ZIP checksums.
PACKAGES = {
    '3t': ('rawdata_BIDS_3T.zip', 13338261594, '3df1128abfcbb813d8fbc5559ca459ab',
           '62d3260181a344f05105297cf831736279671ae8f66484bff00ba6e1b5813508'),
    '7t': ('rawdata_BIDS_7T.zip', 29740421204, 'eb5ceb6b205927fa22e0029b85c9130f',
           '9a606994eaca9d043641d1897ffe0865868abdb1d4f8fdf6a05426fa7efd2595'),
    'manual': ('hippo_subfield.zip', 11940792933, '6fd94aa3e19f7ef2f4206d4ee6976888',
               '9af92c9799eeb98f13d9a1b067b48601fb71484794fb8b8f923ec1f63e82ccbc')}
LEGEND = '0b36ec1b97e522e1f256face443185d81fda12deafc981034507ff77ad960189'


def folder(root):
    src = root / 'paired-anatomy'
    private(src)
    require(not src.is_symlink() and src.stat().st_mode & 0o077 == 0,
            'Use a private, local directory')
    return src


def members(group):
    """Exactly one first non-ND MPRAGE per person per field. Keep no sidecars."""
    require(group in PACKAGES, 'Unrecognized archive')
    if group == 'manual':
        folder = 'hippo_subfield/'
        result = {'legend.txt': (folder + 'subfield label.txt',)}
        for i in INDICES:
            result[f'ref-{i:02}.nii'] = (
                folder + f'7T_T2w_0.7_for_subfield_delineation/t2_s{i:02}_0.7.nii',)
            for side in 'LR':
                result[f'ref-{i:02}-{side}.nii.gz'] = (
                    folder + f'hippo_label/sub-{i:02}-{side}.nii.gz',)
        return result
    acq = 't1mpragesag10isoTI1000' if group == '3t' else 't1wmprage070iso'
    runs = ('',) if group == '3t' else ('', '_run-1')
    return {f't1-{group}-{i:02}.nii.gz': tuple(
        f'rawdata_BIDS_{group.upper()}/sub-{i:02}/anat/sub-{i:02}_acq-{acq}{run}_T1w.nii.gz'
        for run in runs) for i in INDICES}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def validate(rows, group):
    allowed = members(group)
    require(isinstance(rows, dict) and rows.keys() == allowed.keys(),
            'Missing, additional or mispaired entries')
    identity = {}
    for name, paths in allowed.items():
        e = rows[name]
        require(isinstance(e, dict) and set(e) == {'bytes', 'entry_sha256', 'crc', 'file_sha256'}
                and type(e['bytes']) is int and 0 < e['bytes'] <= 650_000_000
                and type(e['crc']) is int and 0 <= e['crc'] < 2**32
                and isinstance(e['file_sha256'], str) and re.fullmatch('[a-f0-9]{64}', e['file_sha256'])
                and e['entry_sha256'] in tuple(sha(t.encode()) for t in paths),
                'Invalid source entry')
        identity[name] = [e['bytes'], e['crc'], e['entry_sha256']]
    require(sha(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode())
            == PACKAGES[group][3], 'Release inventory mismatch')
    require(len({e['file_sha256'] for e in rows.values()}) == len(rows), 'Repeated input')
    if group == 'manual':
        require(rows['legend.txt']['file_sha256'] == LEGEND, 'Wrong label convention')


def read_block(stream):
    while block := stream.read(4 * 1024**2):
        yield block


def inspect(path, entry):
    require(path.is_file() and not path.is_symlink() and path.stat().st_mode & 0o077 == 0,
            'Missing or nonprivate input')
    h, crc, count = hashlib.sha256(), 0, 0
    with path.open('rb') as f:
        for b in read_block(f):
            count += len(b)
            crc = zlib.crc32(b, crc)
            h.update(b)
    return dict(file_sha256=h.hexdigest(), bytes=count, crc=crc, entry_sha256=sha(entry.encode()))


def read_inventory(src, group, *, verify_files=False):
    proof = src / (group + '-verified.json')
    require(proof.is_file() and not proof.is_symlink() and proof.stat().st_size < 64_000,
            'Supply the local release inventory')
    data = json.loads(proof.read_bytes())
    validate(data, group)
    if verify_files:
        for name, paths in members(group).items():
            entry = next(k for k in paths if sha(k.encode()) == data[name]['entry_sha256'])
            require(inspect(src / name, entry) == data[name], 'Private file verification failed')
    return data


def collect(z, group):
    names = z.namelist()
    require(len(set(names)) == len(names), 'Duplicate file in archive')
    selected = {}
    for key, alternatives in members(group).items():
        matches = [n for n in alternatives if n in names]
        require(len(matches) == 1, 'Absent or ambiguous input')
        entry = z.getinfo(matches[0])
        require(0 < entry.file_size <= 650_000_000 and entry.flag_bits & 1 == 0,
                'Unexpected input size or permissions')
        selected[key] = entry
    return selected


def unpack(root, group, archive):
    """Import from intact provider archives for local reproduction, never from a checkout."""
    src = folder(root)
    filename, size, md5, _ = PACKAGES[group]
    path = archive / filename
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == size
            and not path.resolve().is_relative_to(Path(__file__).resolve().parents[2]),
            'Expected intact private archive')
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'md5').hexdigest() == md5, 'Provider digest mismatch')
    rows = {}
    with zipfile.ZipFile(path) as z:
        for name, info in collect(z, group).items():
            target = src / name
            if not target.exists():
                temp = target.with_suffix(target.suffix + '.part')
                with z.open(info) as f, temp.open('xb') as out:
                    for block in read_block(f):
                        out.write(block)
                temp.chmod(0o400)
                temp.replace(target)
            row = inspect(target, info.filename)
            require(row['crc'] == info.CRC and row['bytes'] == info.file_size,
                    'Uncompressed bytes differ from the release')
            rows[name] = row
    validate(rows, group)
    proof = src / (group + '-verified.json')
    if proof.exists():
        require(read_inventory(src, group) == rows, 'Existing inventory changed')
    else:
        write_json(proof, rows)
        proof.chmod(0o400)


def verify(root, groups):
    src = folder(root)
    hashes = set()
    for group in groups:
        rows = read_inventory(src, group, verify_files=True)
        for row in rows.values():
            require(row['file_sha256'] not in hashes, 'Duplicate input across packages')
            hashes.add(row['file_sha256'])
    return len(hashes)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--archives', type=Path, help='Optional local folder of intact release archives')
    p.add_argument('--t1-only', action='store_true')
    args = p.parse_args()
    groups = FIELDS if args.t1_only else tuple(PACKAGES)
    if args.archives:
        for group in groups:
            unpack(args.root, group, args.archives)
    print('Verified private release entries', verify(args.root, groups))
