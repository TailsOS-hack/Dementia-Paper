"""WHV-V3. Rigid intensity alignment. No tissue or tracing data enter the fit."""
from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from cortex import geometry
from cortex.study.paired_masks import SAR_TO_LPS
from cortex.study.prepare import require


def rigid(m):
    require(isinstance(m, np.ndarray) and m.shape == (4, 4) and np.isfinite(m).all()
            and np.allclose(m[3], [0., 0., 0., 1.], rtol=0, atol=1.e-10)
            and np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), rtol=0, atol=1.e-7)
            and abs(np.linalg.det(m[:3, :3]) - 1) < 1.e-7, 'Expected a proper rigid transform')
    return m


def reduce(array, frame):
    """Block means for registration only. Preserve sample centers in scanner space."""
    require(array.ndim == 3 and min(array.shape) >= 8, 'Invalid registration input')
    step = geometry.verify(frame)
    factor = np.maximum(1, np.rint(1. / step).astype(int))
    size = np.asarray(array.shape) // factor
    require(min(size) >= 8 and np.prod(size) <= 50_000_000, 'Unusable alignment grid')
    start = (np.asarray(array.shape) - size * factor) // 2
    cells = array[tuple(slice(a, a + n * k) for a, n, k in zip(start, size, factor, strict=True))]
    if np.any(factor > 1):
        shape = np.stack((size, factor), axis=1).reshape(-1)
        coarse = cells.reshape(tuple(shape)).mean(axis=(1, 3, 5), dtype=np.float32)
    else:
        coarse = np.asarray(cells, dtype=np.float32)
    require(np.isfinite(coarse).all(), 'Invalid registration intensities')
    h = geometry.axis_matrix(start + (factor - 1.) / 2., factor)
    return coarse, frame @ h


def image(array, frame):
    """NumPy z,y,x to ITK x,y,z. ITK points are physical left, posterior, superior."""
    coarse, m = reduce(array, frame)
    lo, hi = np.percentile(coarse[::2, ::2, ::2], [.2, 99.8])
    require(np.isfinite([lo, hi]).all() and hi > lo, 'Constant or invalid registration image')
    pixels = np.clip((coarse - float(lo)) / float(hi - lo), 0., 1.)
    im = sitk.GetImageFromArray(np.asarray(pixels, dtype='f'))
    target = SAR_TO_LPS @ m
    grid = target[:3, 2::-1]
    sizes = np.linalg.norm(grid, axis=0)
    im.SetSpacing(tuple(map(float, sizes)))
    im.SetOrigin(tuple(map(float, target[:3, 3])))
    im.SetDirection(tuple((grid / sizes).reshape(-1)))
    for pos in geometry.bounds(coarse.shape):
        physical = im.TransformContinuousIndexToPhysicalPoint(pos[::-1].tolist())
        require(np.linalg.norm(geometry.apply(target, pos) - physical) < 1.e-6,
                'Reader geometry changed during intensity preparation')
    return im


def transform_matrix(tx):
    """Extract the complete physical affine including the rotation center."""
    origin = np.asarray(tx.TransformPoint((0., 0., 0.)))
    m = np.eye(4)
    m[:3, 3] = origin
    m[:3, :3] = np.array([tx.TransformPoint(x.tolist()) for x in np.eye(3)]).T - origin[:, None]
    m = rigid(SAR_TO_LPS.T @ m @ SAR_TO_LPS)
    for xyz in ((1., 2., 3.), (39., -23., 15.), (-57., 71., -29.)):
        world = geometry.apply(SAR_TO_LPS, xyz)
        expected = geometry.apply(SAR_TO_LPS.T, tx.TransformPoint(world.tolist()))
        require(np.linalg.norm(geometry.apply(m, xyz) - expected) < 1.e-6,
                'Transform does not preserve physical coordinates')
    return m


def align(fixed, moving, seed):
    """Estimate the fixed-to-moving physical map by a single deterministic fit."""
    require(fixed.GetDimension() == moving.GetDimension() == 3 and int(seed) > 0,
            'Invalid registration inputs')
    obj = sitk.CenteredTransformInitializerFilter
    initial = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(), obj.GEOMETRY)
    fit = sitk.ImageRegistrationMethod()
    fit.SetNumberOfThreads(1)
    fit.SetNumberOfWorkUnits(1)
    fit.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
    fit.SetMetricSamplingStrategy(fit.RANDOM)
    # Target a similar number of points at each resolution and across fields.
    fractions = [min(.85, 110000. * s**3 / np.prod(fixed.GetSize())) for s in (4, 2, 1)]
    fit.SetMetricSamplingPercentagePerLevel(fractions, int(seed))
    fit.SetInterpolator(sitk.sitkLinear)
    fit.SetOptimizerAsRegularStepGradientDescent(learningRate=2., minStep=.02,
        numberOfIterations=120, relaxationFactor=.6, gradientMagnitudeTolerance=1.e-7)
    fit.SetOptimizerScalesFromPhysicalShift()
    fit.SetShrinkFactorsPerLevel([4, 2, 1])
    fit.SetSmoothingSigmasPerLevel([2., 1., .5])
    fit.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    fit.SetInitialTransform(initial, inPlace=False)
    tx = fit.Execute(fixed, moving)
    score = float(fit.GetMetricValue())
    samples = int(fit.GetMetricNumberOfValidPoints())
    require(np.isfinite(score) and abs(score) < 1.e6 and samples > 0,
            'Invalid optimized similarity')
    return dict(matrix=transform_matrix(tx).tolist(), metric=score, points=samples,
                final_step=int(fit.GetOptimizerIteration()), seed=int(seed))


def cycle(forward, reverse, center):
    center = np.asarray(center, dtype=float)
    require(center.shape == (3,) and np.isfinite(center).all(), 'Missing display center')
    probes = center + np.concatenate((np.zeros((1, 3)), np.eye(3), -np.eye(3))) * 40.
    points = geometry.apply(rigid(reverse), geometry.apply(rigid(forward), probes))
    distance = np.linalg.norm(points - probes, axis=1)
    return dict(center=float(distance[0]), maximum=float(distance.max()),
                flagged=bool(distance.max() > 3.))


def pair(t1, trace_intensity, center, seed):
    record = {}
    for i, (key, a, b) in enumerate((('forward', t1, trace_intensity),
                                      ('reverse', trace_intensity, t1))):
        try:
            record[key] = align(a, b, seed + i)
        except (RuntimeError, ValueError):
            record[key] = None
    if record['forward'] is None or record['reverse'] is None:
        record['cycle'] = dict(center=None, maximum=None, flagged=True)
    else:
        record['cycle'] = cycle(*(np.asarray(record[k]['matrix']) for k in ['forward', 'reverse']),
                                center)
    return record
