"""WHV-V4. Read 348 bytes per structural T1. No image arrays from participants."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from unittest.mock import patch
import zipfile
import zlib

import nibabel as nib
import numpy as np

from cortex import scan
from cortex.study.prepare import require


SOURCE = '10.5281/zenodo.20281403'
SIZE = 1_430_995_487
MD5 = 'd1c16305278bdc5342520b1e55be6323'
BASE = 'v5 Paired 64mT and 3T Brain MRI Scans of Healthy Subjects for Neuroimaging Research/Data/'
GROUPS = ('portable', 'lowres', 'highres')
LOW = re.compile(r'64mT data/(sub-[0-9]{4})/(ses-[0-9]{2})/anat/\1_\2_run-1_T1w\.nii\.gz')
HIGH = re.compile(r'3T data/(sub-[0-9]{4})/anat/\1_acq-(lowres|highres)_T1w\.nii\.gz')
N = 348
LIMIT = 0.02


def source(root):
    folder = root/'leiden-resolution'
    path = folder/'source.zip'
    require(folder.resolve() == root.resolve()/folder.name and not path.is_symlink() and path.is_file()
            and path.stat().st_size == SIZE, 'Missing or changed public archive')
    with path.open('rb') as h:
        # Match the provider's published release checksum.
        result = hashlib.file_digest(h, lambda: hashlib.md5(usedforsecurity=False))
    require(result.hexdigest() == MD5, 'Public archive checksum mismatch')
    return path


def directory(entries):
    """Assign protocols by file names alone. Leave localizers completely unopened."""
    selected = []
    by_group = {k:set() for k in GROUPS}
    for item in entries:
        name = item.filename
        if not name.lower().endswith(('_t1w.nii.gz','_t1w.nii')):
            continue
        require(name.startswith(BASE) and not item.flag_bits & 1 and
                0 < item.file_size <= 512*1024**2, 'Unexpected structural entry')
        s = name[len(BASE):]
        match = LOW.fullmatch(s)
        if match:
            group = 'portable'
            key = match.groups()
        else:
            match = HIGH.fullmatch(s)
            require(match, 'Unclassified structural entry')
            group = match[2]
            key = (match[1],)
        require(key not in by_group[group], 'Multiple structural entries in one session')
        by_group[group].add(key)
        selected.append((group,item))
    counts = [len(by_group[g]) for g in GROUPS]
    require(counts == [86,11,11] and by_group['highres'] == by_group['lowres'],
            'Review release coverage before continuing')
    return selected, len({sub for sub,_ in by_group['portable']})


def header(z, item):
    """Bound the inflated prefix. Never request image content from the gzip reader."""
    obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
    data = bytearray()
    with z.open(item) as h:
        for _ in range(256):
            chunk = h.read(256)
            require(chunk, 'Truncated header')
            data.extend(obj.decompress(chunk, N-len(data)))
            if len(data) == N:
                return bytes(data)
    raise ValueError('Header exceeds bound')


@dataclass(repr=False)
class Grid:
    shape: tuple
    spacing: tuple
    q: np.ndarray | None
    s: np.ndarray | None


def parse(data):
    require(len(data)==N and data[344:] == b'n+1\0', 'Expected single-image NIfTI-1')
    h = nib.Nifti1Header(binaryblock=data,check=False)
    require(h['sizeof_hdr']==N and h.get_xyzt_units()[0]=='mm' and
            np.isfinite(h['vox_offset']) and h['vox_offset']>=352, 'Missing metric image geometry')
    shape = tuple(map(int,h.get_data_shape()))
    spacing = tuple(map(float,h.get_zooms()))
    require(len(shape)==3 and min(shape)>0 and max(shape)<=1024 and
            np.prod(shape)<=64_000_000 and np.all(np.isfinite(spacing)) and
            min(spacing)>0 and max(spacing)<=10, 'Invalid stored dimensions')
    q, qc = h.get_qform(coded=True)
    s, sc = h.get_sform(coded=True)
    require(qc in range(6) and sc in range(6),'Unknown spatial transform')
    return Grid(shape,spacing,q,s)


def usable(grid):
    forms = [m for m in (grid.s,grid.q) if m is not None]
    if not forms:
        return 'absent',None
    for m in forms:
        a = m[:3,:3]
        sizes = np.linalg.norm(a, axis=0)
        if (not np.isfinite(m).all() or min(sizes)<.2 or max(sizes)>10 or
                not np.allclose(sizes,grid.spacing,atol=1e-4,rtol=0) or
                not np.allclose((a/sizes).T@(a/sizes),np.eye(3),atol=2e-4,rtol=0)):
            return 'invalid',None
    if len(forms)==2:
        corners = np.indices((2,2,2)).reshape(3,-1)*(np.array(grid.shape)[:,None]-1)
        delta = (forms[0]-forms[1])[:3]@np.vstack((corners,np.ones(8)))
        if np.max(np.linalg.norm(delta,axis=0))>LIMIT:
            return 'ambiguous',None
    return 'ok',forms[0]


class StopBeforeDisplay(Exception):
    pass


def exercise(shape,matrix):
    """Call the actual entry condition with artificial data and a hard stop."""
    sar = matrix[np.ix_([2,1,0,3],[2,1,0,3])].copy()
    sar[:3,3] = 0.
    fake = np.broadcast_to(np.uint8(0), shape[::-1])
    with patch.object(scan,'display_grid',side_effect=StopBeforeDisplay) as display, \
         patch.object(scan,'segment',side_effect=AssertionError('Segmentation forbidden')):
        try:
            scan.isolate(fake,sar)
        except StopBeforeDisplay:
            display.assert_called_once()
            return True
        except ValueError as e:
            require('high-resolution 3D T1' in str(e), 'Unexpected geometry failure')
            display.assert_not_called()
            return False
    raise AssertionError('Missed sentinel')


def result(grid):
    reason, m = usable(grid)
    if m is None:
        return reason
    return 'reached' if exercise(grid.shape,m) else 'blocked'


def collect(path):
    counters = {k:Counter() for k in GROUPS}
    with zipfile.ZipFile(path) as z:
        items,folders = directory(z.infolist())
        for group,entry in items:
            grid = parse(header(z,entry))
            counters[group][result(grid)] += 1
    return dict(release=SOURCE,low_field_folders=folders,protocols=counters)
