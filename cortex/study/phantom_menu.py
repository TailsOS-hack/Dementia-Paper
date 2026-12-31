"""Regression test for preliminary structure and privacy hints. No patient inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
import warnings
import zipfile

import pydicom

from cortex import dicom_io, series_menu
from cortex.study import phantom_source as src
from cortex.study.cache import private
from cortex.study.prepare import digest, require


def previous(folder):
    first = folder / "summary.json"
    second = folder / "recheck.json"
    require(all(p.is_file() and not p.is_symlink() for p in (first, second)),
            'Run both earlier comparisons')
    summary, check = (json.loads(p.read_bytes()) for p in (first, second))
    home = Path(__file__).resolve().parent
    require(summary['method'] == src.method() and check['source'] == digest(first)
            and check['review'] == digest(home / 'phantom_audit.py')
            and summary['reader_program'] == digest(home / 'phantom_reader.py')
            and summary['geometry_program'] == digest(home / 'phantom_geometry.py'),
            'Previous version mismatch')
    require([check['sets'][k]['series'] for k in 'ABC'] == [25, 26, 29] and
            [check['sets'][k]['privacy'] for k in 'ABC'] == [0, 0, 29],
            'Previous calibration results changed')
    return check['sets']


def inspect_series(z, objects):
    """Independent top-level, classic single-frame check."""
    sizes, thicknesses, privacy = set(), [], False
    tags = ['Rows', 'Columns', 'SliceThickness', 'PatientIdentityRemoved',
            'BurnedInAnnotation', 'RecognizableVisualFeatures', 'SOPClassUID']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for obj in objects:
            d = pydicom.dcmread(BytesIO(z.read(obj.member)), stop_before_pixels=True,
                                specific_tags=tags)
            require(obj.frames == 1 and d.SOPClassUID == pydicom.uid.MRImageStorage,
                    'Classic storage required')
            sizes.add((int(d.Rows), int(d.Columns)))
            thicknesses.append(float(d.get('SliceThickness') or 0))
            privacy |= (str(d.get('PatientIdentityRemoved', '')).strip().upper() == 'NO'
                        or str(d.get('RecognizableVisualFeatures', '')).strip().upper() == 'YES'
                        or str(d.get('BurnedInAnnotation', '')).strip().upper() == 'YES')
    lo, hi = min(thicknesses), max(thicknesses)
    valid = (all(0 < x <= 2.0 for x in thicknesses)
             and hi - lo <= max(.0001, .00001 * hi))
    require(len(sizes) == 1, 'Inconsistent image dimensions in a series')
    nr, nc = sizes.pop()
    return len(objects), nr, nc, privacy, valid, lo, hi


def audit_row(row, expected, position):
    n, nr, nc, privacy, valid, lo, hi = expected
    columns = {'id', 'slices', 'rows', 'columns', 'label', 'sequence', 'spacing', 'hints', 'nominal'}
    require(set(row) == columns and
            row['label'] == f'Series {position} · {n} slices · {nc} × {nr}'
            and (row['id'], row['slices'], row['rows'], row['columns']) ==
            (str(position), n, nr, nc), 'Selection number or label mismatch')
    require(row['sequence'] in ('T1', 'T2', 'T2_STAR', 'DIFFUSION', 'FLUID_ATTENUATED',
                                'Unspecified', 'Mixed'), 'Invalid acquisition text')
    spacing = row['spacing']
    require(spacing is None or (len(spacing) == 3 and
            all(type(v) in (float, int) and math.isfinite(v) for v in spacing)), 'Invalid spacing')
    hints = row['hints']
    require(set(hints) <= {'contrast', 'thickness', 'projection', 'parts', 'derived', 'processed',
                            'timing', 'dimensions', 'extent', 'mixed', 'privacy'}
            and len(hints) == len(set(hints)), 'Unknown or duplicate menu flag')
    require(('privacy' in hints) == privacy and ('thickness' in hints) != valid,
            'Independent warning mismatch')
    nominal = row['nominal']
    if valid:
        require(type(nominal) is float and lo - .00051 <= nominal <= hi + .00051,
                'Nominal value disagreement')
    else:
        require(nominal is None, 'Unverified thickness displayed')
    return (row['sequence'], tuple(hints), nominal)

def compare(z, members, label, prior):
    groups, _, stats = src.groups(z, members, label)
    require(stats['series'] == prior['series'] and stats['images'] == src.N[label],
            'Unexpected inventory size')
    check = [inspect_series(z, batch) for batch in groups]
    require(sum(v[3] for v in check) == prior['privacy'], 'Privacy check disagrees with earlier study')
    arranged = sorted(((item, j) for j, group in enumerate(groups) for item in group),
                      key=lambda pair: pair[0].member)
    runs = []
    for order in (arranged, arranged[::-1]):
        upload = src.zip_memory(z, [item for item, _ in order])
        indices = list(dict.fromkeys(j for _, j in order))
        try:
            dicom_io.read_scan(upload)
        except dicom_io.SeriesSelectionRequired as exc:
            menu = series_menu.choices(upload, exc.choices)
        else:
            raise RuntimeError('Expected multiple series')
        require(len(menu) == len(groups), 'Series missing from menu')
        current = {}
        for i, j in enumerate(indices):
            current[j] = audit_row(menu[i], check[j], i + 1)
        runs.append(current)
        del upload
    require(runs[0] == runs[1], 'A series warning changed with file order')
    flags = Counter(h for _, codes, _ in runs[0].values() for h in codes)
    return dict(objects=len(arranged), series=len(groups), orders=2,
                signals=dict(flags), clear=sum(not a[1] for a in runs[0].values()))


def run(root):
    folder = src.folder(root)
    private(folder)
    baseline = previous(folder)
    with zipfile.ZipFile(folder / 'upstream.zip') as z:
        members = src.inventory(z)
        src.verify(z, members)
        results = {}
        for label in 'ABC':
            results[label] = compare(z, members, label, baseline[label])
            print('Calibration menu', label, results[label], flush=True)
    evidence = dict(inputs=digest(folder / 'recheck.json'),
                    program=digest(Path(__file__)), menu=digest(Path(series_menu.__file__)),
                    results=results)
    path = folder / 'menu.json'
    require(not path.is_symlink(), 'Unexpected path')
    if not path.exists():
        with path.open('x') as f:
            json.dump(evidence, f, sort_keys=True, indent=2, allow_nan=False)
            f.write('\n')
    require(evidence == json.loads(path.read_bytes()), 'A previous receipt differs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    run(parser.parse_args().root)
