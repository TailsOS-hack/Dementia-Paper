"""WHV-V3. Evaluate sealed display masks and T2 alignments without fitting a model."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import nibabel as nib

from cortex import geometry
from cortex.study import paired_regions as regions, paired_alignment as registration
from cortex.study import paired_masks as masks, paired_release as release
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

DRAWS, SEED = 10_000, 26075713
DIFFERENCE = '7t-minus-3t'


def same_grid(a, b):
    shape = tuple(a['shape'])
    require(shape == tuple(b['shape']), 'Reference dimension mismatch')
    x, y = [geometry.apply(np.asarray(t['frame']), geometry.bounds(shape)) for t in (a, b)]
    require(np.linalg.norm(x-y, axis=1).max() <= .02, 'Reference orientation or origin differs')


def traced(src, known, i, target):
    result = {}
    for side in regions.SIDES:
        path = registration.supplied(src, known, f'ref-{i:02}-{side}.nii.gz')
        im = nib.load(path)
        m = masks.frame(im)
        values = np.asanyarray(im.dataobj).transpose(2, 1, 0)
        same_grid(target, dict(shape=values.shape, frame=m))
        result[side] = regions.manual(values, m)
        del values
    return regions.check_pair(result)


def inferred(out, i, field, display, receipt, align):
    path = out / (masks.key(i, field) + '.npz')
    require(receipt['accepted'] and digest(path) == receipt['hash'],
            'Ineligible or changed input mask')
    with np.load(path, allow_pickle=False) as f:
        matrix, labels = f['frame'], f['mask']
    require(labels.shape == tuple(display['shape'])
            and np.array_equal(matrix, np.asarray(display['frame']))
            and align['key'] == masks.key(i, field), 'Segmentation frame mismatch')
    return regions.estimated(labels, matrix)


def facts(base):
    row = dict(estimate=base['accepted'], qc=base.get('quality'))
    if base['accepted']:
        require(type(row['qc']) is bool, 'Missing quality indicator')
    return row


def compare(estimate, reference, transform):
    outcomes = regions.experiment(estimate, reference, transform)
    return outcomes, ('outside' if outcomes['main'] is None else None)


def analyze(src, out, known, case, mask, alignment):
    idx, field = case
    require(mask['name'] == alignment['key'] == masks.key(idx, field), 'Pair mismatch')
    details = facts(mask)
    details['forward'] = alignment.get('forward') is not None
    details['reverse'] = alignment.get('reverse') is not None
    details['cycle'] = alignment.get('cycle', dict(flagged=True, center=None, maximum=None))
    if not mask['accepted']:
        return dict(**details, problem='segmentation')
    if not details['forward']:
        return dict(**details, problem=alignment.get('failure', 'registration'))
    try:
        a = inferred(out, idx, field, alignment['display'], mask, alignment)
    except ValueError:
        # A changed archive must halt evaluation even if a comparison could be omitted.
        require(digest(out / (mask['name']+'.npz')) == mask['hash'], 'Segmentation changed')
        return dict(**details, problem='display_labels')
    try:
        b = traced(src, known, idx, alignment['target'])
    except ValueError:
        for s in regions.SIDES:
            registration.supplied(src, known, f'ref-{idx:02}-{s}.nii.gz')
        return dict(**details, problem='tracing')
    result, problem = compare(a, b, np.asarray(alignment['forward']['matrix']))
    return dict(**details, result=result, problem=problem)


def summary_values(item):
    if item['problem'] is not None:
        return {}
    result = item['result']
    m = result['main']['measures']
    point = m['both']['dice']
    values = dict(m['both'], signed_volume=result['volume']['both']['relative'],
                  absolute_volume=abs(result['volume']['both']['relative']),
                  left=m['L']['dice'], right=m['R']['dice'])
    if not item['cycle']['flagged']:
        values['unflagged'] = point
    if item['qc']:
        values['passing_qc'] = point
    if result['inverse'] is not None:
        inverse = result['inverse']['measures']['both']['dice']
        values.update(inverse=inverse, direction_change=inverse-point)
    shifted = {name: result[name]['measures']['both']['dice']
               for name in regions.SHIFTS if result[name] is not None}
    values.update(shifted)
    if len(shifted) == 6:
        by_axis = list(shifted.values())
        average = sum(by_axis) / len(by_axis)
        values.update(shift_mean=average, shift_difference=average-point,
                      shift_low=min(by_axis), shift_high=max(by_axis))
    return values


METRICS = ('dice', 'covered', 'inside', 'left', 'right', 'signed_volume', 'absolute_volume',
           'unflagged', 'passing_qc', 'inverse', 'direction_change',
           'shift_mean', 'shift_difference', 'shift_low', 'shift_high', *regions.SHIFTS)


def estimate(values, samples):
    n = len(values)
    if n == 0:
        return dict(n=0, mean=None, interval=None)
    data = np.asarray(values, dtype=float)
    require(data.shape == (n,) and np.isfinite(data).all(), 'Incomplete resampling input')
    resampled = data[samples].mean(axis=1)
    return dict(n=n, mean=float(data.mean()),
                interval=np.percentile(resampled, [2.5, 97.5], method='linear').tolist())


def aggregate(rows):
    require(set(rows) == set(masks.SCHEDULE), 'Need the full repeated cohort')
    schedule = list(release.INDICES)
    denom = len(schedule)
    subjects = {k: summary_values(v) for k, v in rows.items()}
    results, flow = {}, {}
    # Reuse draws for identical sets of people. Resample the within-person
    # differences directly. Each interval conditions on its eligible subset.
    draws = {}
    for field in (*release.FIELDS, DIFFERENCE):
        stats = {}
        for metric in METRICS:
            available = {}
            for i in schedule:
                if field == DIFFERENCE:
                    if all(metric in subjects[i, f] for f in release.FIELDS):
                        available[i] = subjects[i, '7t'][metric] - subjects[i, '3t'][metric]
                elif metric in subjects[i, field]:
                    available[i] = subjects[i, field][metric]
            key = tuple(available)
            if key not in draws:
                n = len(key)
                draws[key] = np.random.default_rng(SEED).integers(0, max(n, 1), (DRAWS, n))
            stats[metric] = estimate(list(available.values()), draws[key])
            if metric == 'dice':
                if field == DIFFERENCE:
                    # A one-sided failure leaves the other field's Dice known.
                    # Complete only missing measurements, preserving this value.
                    bounds = [sum(subjects[i, '7t'].get('dice', high)
                                  - subjects[i, '3t'].get('dice', 1-high)
                                  for i in schedule)/denom for high in (0, 1)]
                else:
                    bounds = [(sum(available.values()) + (denom-len(available))*high)/denom
                              for high in (0, 1)]
                stats[metric]['bounds'] = bounds
        results[field] = stats
        if field == DIFFERENCE:
            continue
        group = [rows[i, field] for i in schedule]
        gaps = [e['cycle']['maximum'] for e in group if e['cycle']['maximum'] is not None]
        flow[field] = dict(total=denom, estimated=sum(e['estimate'] for e in group),
             quality=sum(e['qc'] is True for e in group), forward=sum(e['forward'] for e in group),
             reverse=sum(e['reverse'] for e in group), cycles=len(gaps),
             flagged=sum(e['cycle']['flagged'] for e in group),
             mean_gap=sum(gaps)/len(gaps) if gaps else None, max_gap=max(gaps, default=None),
             missing=dict(Counter(e['problem'] for e in group if e['problem'] is not None)))
        require(stats['dice']['n'] + sum(flow[field]['missing'].values()) == denom,
                'Missing comparison lost from denominator')
    return dict(results=results, flow=flow)


def setup(root):
    src, out, receipt, _ = masks.verified(root)
    files = release.read_inventory(src, 'manual')
    accepted, proof = masks.completion(out, receipt)
    require(read(out / 'complete.json') == proof, 'Mask set changed')
    alignments, poses = registration.verified(root)
    method = dict(version='WHV-V3', segmentation=digest(out / 'complete.json'), registration=poses,
             outcome=digest(Path(__file__)), geometry=digest(Path(regions.__file__)),
             draws=DRAWS, seed=SEED, source=release.RELEASE)
    dest = root / 'paired-overlap'
    private(dest)
    require(not dest.is_symlink() and dest.stat().st_mode & 0o077 == 0, 'Private comparison folder needed')
    return src, out, files, accepted, alignments, method, dest


def main(root):
    src, out, files, accepted, alignments, method, dest = setup(root)
    proof = masks.lock(dest / 'method.json', method)
    require(release.verify(root, tuple(release.PACKAGES)) == 101, 'Release changed')
    rows, hashes = {}, {}
    for j, case in enumerate(masks.SCHEDULE):
        name = masks.key(*case)
        path = dest / (name + '.json')
        if not path.exists():
            obs = analyze(src, out, files, case, accepted[j], alignments[case])
            write_json(path, dict(key=name, method=proof, item=obs))
        entry = read(path)
        require(entry['key'] == name and entry['method'] == proof, 'Unpaired result')
        hashes[name] = digest(path)
        rows[case] = entry['item']
        if (j + 1) % 5 == 0:
            print('Paired anatomy ·', j + 1, 'of', len(masks.SCHEDULE), flush=True)
    require(setup(root)[-2] == method, 'Method changed')
    report = aggregate(rows)
    masks.lock(dest / 'summary.json', dict(method=method, records=hashes, **report))
    print('Paired anatomy · complete comparisons', report['results'][DIFFERENCE]['dice']['n'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
