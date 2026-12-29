"""Independent frame checks and private segmentation, WHV-V3. No classifier."""
from __future__ import annotations
import argparse
from itertools import product
from pathlib import Path
import time
import nibabel as nib
import numpy as np
import SimpleITK as sitk

from cortex import anatomy, geometry, scan
from cortex.study import paired_release as release, prepare
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

ORDER = (2, 1, 0, 3)
SAR_TO_LPS = np.array([[0., 0., -1., 0.], [0., -1., 0., 0.],
                       [1., 0., 0., 0.], [0., 0., 0., 1.]])
SCHEDULE = tuple(product(release.INDICES, release.FIELDS))
T1 = {'3t': ((192, 224, 256), 1.), '7t': ((256, 320, 320), .7)}
SPEC = Path(__file__).resolve().parents[2] / 'docs' / 'whole-volume' / 'paired-anatomy.md'


def to_sar(affine):
    return np.asarray(affine, dtype=float)[np.ix_(ORDER, ORDER)]


def frame(image):
    """Accept coded orthogonal NIfTI frames, with ≤0.02 mm corner disagreement."""
    require(image.ndim == 3 and min(image.shape) > 1 and max(image.shape) <= 1024
            and np.prod(image.shape, dtype=float) < 200_000_000
            and image.header.get_xyzt_units()[0] == 'mm', 'Unexpected dimensions or units')
    q, qcode = image.get_qform(coded=True)
    s, scode = image.get_sform(coded=True)
    require(qcode > 0 or scode > 0, 'Unspecified spatial frame')
    coded = [m for m in (q, s) if m is not None]
    for m in coded:
        geometry.verify(m)
    points = geometry.bounds(image.shape)
    x, y = (geometry.apply(m, points) for m in (coded[0], coded[-1]))
    require(np.max(np.linalg.norm(x - y, axis=1)) <= .02, 'Spatial frames disagree')
    mat = to_sar(coded[-1])
    require(np.allclose(geometry.apply(mat, points[:, ::-1]), y[:, ::-1], rtol=0, atol=1e-7),
            'Voxel permutation changed physical coordinates')
    return mat


def confirm(path, raw, mat):
    """Compare all pixel values and eight corner displacements including origins."""
    image = sitk.ReadImage(str(path), sitk.sitkFloat32)
    require(image.GetDimension() == 3 and image.GetSize() == raw.shape[::-1]
            and image.GetNumberOfComponentsPerPixel() == 1
            and np.array_equal(sitk.GetArrayViewFromImage(image), raw), 'Disagreeing readers')
    corners = np.array(list(product(*[(0, n - 1) for n in raw.shape])))
    expected = geometry.apply(SAR_TO_LPS @ mat, corners)
    found = np.asarray([image.TransformIndexToPhysicalPoint(list(map(int, k[::-1]))) for k in corners])
    error = float(np.linalg.norm(expected - found, axis=1).max())
    require(error <= .02, 'Independent physical coordinates disagree')
    return error


def source(src, i, field):
    require((i, field) in SCHEDULE, 'Unknown acquisition')
    name = f't1-{field}-{i:02}.nii.gz'
    path = src / name
    entry = release.read_inventory(src, field)[name]
    require(not path.is_symlink() and digest(path) == entry['file_sha256'], 'T1 file changed')
    im = nib.load(path)
    matrix = frame(im)
    shape, step = T1[field]
    require(im.shape == shape and np.allclose(geometry.verify(matrix), step, atol=2e-5, rtol=0),
            'Unexpected T1 sampling')
    pixels = np.ascontiguousarray(im.get_fdata(dtype=np.float32, caching='unchanged').transpose(2, 1, 0))
    require(np.isfinite(pixels).all(), 'Nonfinite intensities')
    error = confirm(path, pixels, matrix)
    return pixels, matrix, error


def identity(src):
    return dict(protocol=digest(SPEC), version='WHV-V3', release=release.RELEASE,
                inventories=[digest(src / (k + '-verified.json')) for k in release.FIELDS],
                methods={m.__name__: digest(Path(m.__file__)) for m in
                         (scan, anatomy, prepare, geometry, release)},
                extraction=digest(Path(__file__)), model=anatomy.MODEL_DIGEST,
                versions=[nib.__version__, sitk.Version_VersionString(), np.__version__])


def key(i, field):
    require((i, field) in SCHEDULE, 'Expected a scheduled input')
    return f'{i:02}-{field}'


def lock(path, expected):
    if not path.exists():
        write_json(path, expected)
    require(not path.is_symlink() and expected == read(path), 'Receipt changed')
    return digest(path)


def directory(root):
    dest = root / 'paired-masks'
    private(dest)
    require(not dest.is_symlink() and dest.stat().st_mode & 0o077 == 0,
            'Use a private segmentation directory')
    return dest


def axes(root):
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
    src, out = release.folder(root), directory(root)
    require(release.verify(root, release.FIELDS) == 40, 'T1 count mismatch')
    spec = lock(out / 'method.json', identity(src))
    meta = {}
    for i, field in SCHEDULE:
        x, matrix, err = source(src, i, field)
        meta[key(i, field)] = dict(corner_error=err, voxels=x.size, shape=list(x.shape),
                                    frame=matrix.tolist(), volume=release.sha(memoryview(x)))
        del x
    require(len(set(t['volume'] for t in meta.values())) == len(SCHEDULE), 'Duplicate array')
    lock(out / 'frames.json', dict(method=spec, entries=meta))
    print('Verified T1 volumes', len(meta), 'voxels', sum(t['voxels'] for t in meta.values()),
          'max. corner gap in mm', round(max(t['corner_error'] for t in meta.values()), 6))


def verified(root):
    src, out = release.folder(root), directory(root)
    method = out / 'method.json'
    require(identity(src) == read(method), 'Unexpected preprocessing change')
    receipt = out / 'frames.json'
    meta = read(receipt)
    require(meta['method'] == digest(method)
            and sorted(meta['entries']) == sorted(key(*q) for q in SCHEDULE),
            'Incomplete T1 verification')
    return src, out, digest(receipt), meta['entries']


def checked_input(src, meta, i, field):
    x, matrix, err = source(src, i, field)
    row = meta[key(i, field)]
    require(release.sha(memoryview(x)) == row['volume']
            and matrix.tolist() == row['frame'] and list(x.shape) == row['shape']
            and err == row['corner_error'], 'Reopened T1 changed')
    return x, matrix


def check(out, receipt, i, field):
    name = key(i, field)
    item = read(out / (name + '.json'))
    require(item['receipt'] == receipt and item['name'] == name and type(item['accepted']) is bool,
            'Mask receipt mismatch')
    result = out / (name + '.npz')
    if item['accepted']:
        require(digest(result) == item['hash'] and type(item['quality']) is bool,
                'Changed or malformed mask')
    else:
        require(not result.exists() and item['failure'] == 'segmentation', 'Unexpected failed record')
    return item


def completion(out, receipt):
    rows = [check(out, receipt, *q) for q in SCHEDULE]
    proof = dict(receipt=receipt, records=[digest(out / (key(*q) + '.json')) for q in SCHEDULE])
    return rows, proof


def segment(root):
    src, out, receipt, meta = verified(root)
    for n, (i, field) in enumerate(SCHEDULE, 1):
        name = key(i, field)
        record = out / (name + '.json')
        if record.exists():
            check(out, receipt, i, field)
            continue
        start = time.monotonic()
        x, matrix = checked_input(src, meta, i, field)
        item = dict(receipt=receipt, name=name)
        try:
            structures = scan.isolate(x, matrix)
        except ValueError:
            item.update(accepted=False, failure='segmentation')
        else:
            try:
                geometry.qc(x, structures.original_labels, matrix)
            except ValueError:
                quality = False
            else:
                quality = True
            target = out / (name + '.npz')
            require(not target.exists(), 'Resolve interrupted output before resuming')
            temp = target.with_suffix('.next')
            with temp.open('wb') as stream:
                np.savez_compressed(stream, mask=structures.labels, frame=structures.display_frame)
            temp.replace(target)
            item.update(accepted=True, quality=quality, hash=digest(target))
            del structures
        del x
        write_json(record, item)
        check(out, receipt, i, field)
        print(f'Paired T1 · {n}/{len(SCHEDULE)} · {time.monotonic()-start:.1f} s', flush=True)
    rows, proof = completion(out, receipt)
    require(verified(root)[2] == receipt, 'Method or inputs changed during segmentation')
    lock(out / 'complete.json', proof)
    print('Finished', len(rows), 'checks with', sum(e['accepted'] for e in rows), 'usable masks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('action', choices=['axes', 'segment'])
    args = parser.parse_args()
    (axes if args.action == 'axes' else segment)(args.root)
