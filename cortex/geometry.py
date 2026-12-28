"""Scan geometry shared between local inference and the development experiment.

Arrays are ordered (slice, row, column). The internal affine maps their integer
centres to physical coordinates in mm, ordered superior, anterior, right (SAR).
The DICOM reader converts from patient LPS once, at its boundary.
"""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from nibabel.orientations import io_orientation, apply_orientation, inv_ornt_aff

SIDE = 64
GRID_SHAPE = (SIDE,) * 3
REGIONS = ((3, 42), (2, 41), (4, 43), (17, 53), (5, 44), (18, 54), (24,), (10, 49))
CHANNELS = ('intensity', 'intracranial', 'cortex', 'white', 'lateral', 'hippocampus',
            'inferior horn', 'amygdala', 'CSF', 'thalamus')


def check(valid, msg):
    if not valid:
        raise ValueError(msg)


def apply(matrix, xyz):
    # Explicit three-term contraction avoids spurious BLAS status flags on
    # some Apple Accelerate versions for large, very narrow matrices.
    out = np.einsum('...i,ji->...j', np.asarray(xyz), matrix[:3, :3]) + matrix[:3, 3]
    check(np.isfinite(out).all(), 'Nonfinite spatial coordinate.')
    return out


def bounds(shape):
    return np.array(list(itertools.product(*[(-.5, n-.5) for n in shape])))


def axis_matrix(origin, step):
    m = np.eye(4)
    m[:3, :3] = np.diag(np.broadcast_to(step, 3))
    m[:3, 3] = origin
    return m


def verify(affine):
    check(affine.shape == (4,4) and np.isfinite(affine).all()
          and np.allclose(affine[3], (0,0,0,1)), 'Invalid scan transform.')
    linear = affine[:3,:3]
    sizes = np.linalg.norm(linear, axis=0)
    check(np.min(sizes) >= .2 and np.max(sizes) <= 10, 'Unsupported scan spacing.')
    check(np.allclose((linear/sizes).T @ (linear/sizes), np.eye(3), atol=2e-4),
          'Sheared MRI geometry is unsupported.')
    return sizes


def reslice(array, source, destination, shape, order=1):
    """Pull a display image or hard labels. Classifier reduction uses push(), below."""
    mapping = np.linalg.solve(source, destination)
    if tuple(array.shape) == tuple(shape) and np.allclose(mapping, np.eye(4), atol=1e-6):
        return array
    mapping[np.abs(mapping) < 1e-10] = 0
    return ndi.affine_transform(array, mapping, output_shape=tuple(shape), order=order,
                                prefilter=False, mode='grid-constant', cval=0)


def display_grid(volume, affine, step=1.):
    """Canonicalize exact permutations losslessly. Keep the source for analysis."""
    sizes = verify(affine)
    orient = io_orientation(affine)
    a = affine @ inv_ornt_aff(orient, volume.shape)
    reordered = apply_orientation(volume, orient)
    if np.allclose(a[:3,:3], np.eye(3)*step, atol=1e-6):
        return np.ascontiguousarray(reordered), a
    edges = apply(affine, bounds(volume.shape))
    shape = np.ceil(np.ptp(edges, axis=0) / step - 1e-6).astype(int)
    check(shape.max() <= 420 and np.prod(shape) <= 38_000_000, 'Field of view is too large.')
    dst = axis_matrix(edges.min(axis=0)+step/2, step)
    sigma = .5 * np.sqrt(np.maximum(0, (step/sizes)**2-1))
    smooth = ndi.gaussian_filter(volume, sigma, mode='nearest') if sigma.any() else volume
    return reslice(smooth, affine, dst, shape), dst


def overlap(n, m, offset, slope):
    """Exact interval intersections. Entries are fractions of a target cell."""
    check(slope > 0, 'Expected a positive cell width.')
    center = np.arange(n, dtype=float)[None] * slope + offset
    dest = np.arange(m, dtype=float)[:, None]
    w = np.minimum(center + slope/2, dest + .5) - np.maximum(center - slope/2, dest - .5)
    return csr_matrix(np.maximum(w, 0).astype('f'))


def reduce_axis(data, matrix, k):
    a = np.moveaxis(data, k, 0)
    b = (matrix @ a.reshape(len(a), -1)).reshape((matrix.shape[0],) + a.shape[1:])
    return np.moveaxis(b, 0, k)


class Projector:
    """Integrate every input voxel, without nearest-plane selection.

    Orthogonal stacks use three sparse interval-overlap matrices. For oblique
    stacks each voxel is partitioned into eight subcells and each subcell is
    assigned by physical position. This is volume-weighted quadrature, not
    exact polyhedral integration. Both paths conserve included signal mass.
    """
    def __init__(self, shape, affine, grid, target=GRID_SHAPE):
        self.shape = tuple(shape)
        self.target = tuple(target)
        verify(affine)
        verify(grid)
        self.affine = affine
        self.grid = grid
        self.mapping = np.linalg.solve(grid, affine)
        self.ratio = abs(np.linalg.det(self.mapping[:3, :3]))
        self.orientation = io_orientation(self.mapping)
        self.aligned = self.mapping @ inv_ornt_aff(self.orientation, shape)
        self.axis = np.allclose(self.aligned[:3,:3], np.diag(self.aligned.diagonal()[:3]), atol=1e-7)
        if self.axis:
            dims = np.array(shape)[np.argsort(self.orientation[:,0])]
            self.matrices = [overlap(n, m, self.aligned[i,3], self.aligned[i,i])
                             for i, (n, m) in enumerate(zip(dims, target))]

    def push(self, data):
        check(data.shape == self.shape, 'Input geometry mismatch.')
        if self.axis:
            x = apply_orientation(data, self.orientation)
            for i in range(3):
                x = reduce_axis(x, self.matrices[i], i)
            return np.ascontiguousarray(x, dtype=np.float32)
        # Bound the temporary size even on large oblique source images.
        dest = np.zeros(np.prod(self.target), np.float64)
        for base in range(0, self.shape[0], 16):
            block = data[base:base+16]
            idx = np.nonzero(block)
            if not len(idx[0]):
                continue
            val = block[idx].astype('d') * (self.ratio / 8)
            loc = np.stack(idx, 1)
            loc[:,0] += base
            mid = apply(self.mapping, loc)
            for frac in itertools.product((-.25,.25), repeat=3):
                delta = self.mapping[:3,:3] @ frac
                where = np.floor(mid + delta + .5).astype('i')
                keep = np.logical_and(where >= 0, where < self.target).all(1)
                flat = np.ravel_multi_index(where[keep].T, self.target)
                dest += np.bincount(flat, weights=val[keep], minlength=len(dest))
        return dest.reshape(self.target).astype('f')

    def back(self, grid_map):
        check(grid_map.shape == self.target, 'Explanation dimensions differ from model input.')
        return reslice(grid_map, self.grid, self.affine, self.shape)

    def support(self, mask):
        # A linear mapping achieves its extrema at corners of the bounding box.
        # If this whole box lies inside the grid, every included voxel and
        # every subcell of every source plane is geometrically represented.
        box = ndi.find_objects(np.asarray(mask, dtype=bool), max_label=1)
        check(box and box[0], 'No brain estimate available.')
        lo = np.array([s.start for s in box[0]])
        lengths = [s.stop - s.start for s in box[0]]
        edge = apply(self.mapping, bounds(lengths) + lo)
        margin = np.minimum(edge.min(0)+.5, np.array(self.target)-.5-edge.max(0))
        check(margin.min() >= -1e-5, 'Model grid would crop brain anatomy.')
        used = np.flatnonzero(mask.any(axis=(1,2)))
        return dict(acquired=len(mask), brain=len(used), covered=len(used),
                    background=len(mask)-len(used), margin=float(margin.min()),
                    integration='interval' if self.axis else 'subcell')


def make_grid(mask, affine):
    boxes = ndi.find_objects(mask.astype(bool, copy=False), max_label=1)
    check(boxes and boxes[0], 'No brain region found.')
    lo = np.array([s.start for s in boxes[0]])
    edges = apply(affine, bounds([s.stop-s.start for s in boxes[0]]) + lo)
    center = .5 * (edges.max(0) + edges.min(0))
    # At least four unused cells each side for augmentation on the model grid.
    step = max(3.25, np.ptp(edges, axis=0).max() / (SIDE-8))
    return axis_matrix(center - step * (SIDE-1)/2, step)


def qc(volume, labels, affine):
    """Conservative technical screens. Passing them does not certify a scan."""
    sizes = verify(affine)
    check(volume.shape == labels.shape and volume.ndim == 3, 'Segmentation and source do not align.')
    check(np.isfinite(volume).all(), 'Nonfinite pixel values.')
    check(max(sizes) <= 2.0 and min(sizes) >= .4 and min(volume.shape) >= 64,
          'Use a high-resolution whole-head 3D T1 scan with 0.4–2.0 mm spacing.')
    mask = labels > 0
    ml = float(mask.sum() * np.prod(sizes) / 1000)
    check(700 <= ml <= 2350, 'Estimated intracranial volume is outside the supported range.')
    counts = np.bincount(labels.reshape(-1), minlength=61)
    check(min(counts[[2,3,41,42]]) * np.prod(sizes) > 45000 and
          min(counts[[17,53]]) * np.prod(sizes) > 450,
          'Bilateral structures could not be identified reliably.')
    for dim in range(3):
        areas = mask.sum(axis=tuple(i for i in range(3) if i != dim))
        check(max(areas[0], areas[-1]) * np.prod(sizes) / sizes[dim] < 180,
              'Brain tissue reaches the scan margin. Check for incomplete coverage.')
    wm = float(np.median(volume[(labels == 2) | (labels == 41)]))
    gm = float(np.median(volume[(labels == 3) | (labels == 42)]))
    csf = float(np.median(volume[(labels == 4) | (labels == 43)])) if counts[4]+counts[43] else gm
    check(np.isfinite([wm, gm, csf]).all() and wm > gm > csf and
          (wm-gm) > .045*(abs(wm)+1e-5), 'Contrast is inconsistent with a supported T1 MRI.')
    inner = np.flatnonzero(mask.sum((1,2)) >= 500)
    check(len(inner) > 20 and np.all(volume[inner[0]:inner[-1]+1].std((1,2)) > 1e-6),
          'A blank or corrupted frame was found inside the brain.')
    return dict(ml=round(ml,1), white=wm, gray=gm, fluid=csf)


@dataclass
class Prepared:
    features: np.ndarray
    projector: Projector
    coverage: dict
    metrics: dict
    native: np.ndarray | None = None
    outside: np.ndarray | None = None
    regions: np.ndarray | None = None


def prepare(volume, labels, affine=None, study=False):
    """One participant, one model tensor. No model sees demographics here."""
    a = np.eye(4) if affine is None else affine
    metrics = qc(volume, labels, a)
    mask = labels > 0
    grid = make_grid(mask, a)
    p = Projector(volume.shape, a, grid)
    coverage = p.support(mask)
    scaled = np.clip((volume - metrics['fluid']) /
                     (metrics['white'] - metrics['fluid']), -.25, 1.50).astype('f')
    signal = scaled * mask
    maps = [p.push(signal), p.push(mask)]
    check(np.isclose(maps[1].sum(dtype='d'), mask.sum() * p.ratio, rtol=1e-5),
          'Spatial reduction failed to conserve brain volume.')
    sizes = []
    for ids in REGIONS:
        m = (labels == ids[0])
        if len(ids) == 2:
            m |= labels == ids[1]
        sizes.append(m.sum() / mask.sum())
        maps.append(p.push(m))
    result = Prepared(np.stack(maps), p, coverage, metrics)
    if study:
        check(np.allclose(a[:3,:3], np.diag(a.diagonal()[:3])), 'Expected axial pilot input.')
        # No reduction along z. Every acquired plane remains addressable.
        ng = grid.copy()
        ng[0] = a[0]
        native = Projector(volume.shape, a, ng, (volume.shape[0], SIDE, SIDE))
        native.support(mask)
        result.native = native.push(signal)
        result.outside = p.push((~mask) * np.clip(volume / metrics['white'], 0, 1.5))
        result.regions = np.asarray(sizes, dtype='f')
    return result
