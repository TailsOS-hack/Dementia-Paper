"""WHV-L14. Resample the original five missing-score contrasts, preserving pairing."""
from __future__ import annotations
import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch

from cortex.study import (availability_report as prior, center_availability as source,
                          center_capture, center_audit, center_statistics, rank_resampling as rank)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

DOC = prior.PLAN.with_name('rank-resampling.md')
FOLDER = 'rank-endpoints'
GROUPS = prior.CENTERS
ARMS = ('A', 'B', 'E', 'V', 'R', 'J')
PAIRS = source.PAIRS
SEED = 85791
REPS = 10000


def receipt(root):
    signature, twin, clinical = prior.check.inputs(root)
    result = root / prior.FOLDER / 'summary.json'
    check = root / prior.base.train.FOLDER / 'results' / 'recheck.json'
    require(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
                for p in (result, check)), 'Missing prior verification')
    audit = read(check)
    require(audit['source'] == digest(check.with_name('clinical.json')) and
            audit['method'] == clinical['method'] and audit['code'] == digest(Path(center_audit.__file__)),
            'Clinical summary verification changed')
    old = read(result)
    require(old['method'] == dict(source=signature, plan=digest(prior.PLAN),
            code=digest(Path(prior.__file__)), metrics=digest(Path(source.__file__)),
            statistics=digest(Path(source.statistics.__file__))) and
            old['repeat_equal'] and old['repeat'] is None and
            twin['scores_equal'] and twin['calibrations_equal'] and
            twin['identical'] == twin['n'] == 84, 'Prior verification or repeat changed')
    prior.confirm(old['summary'], clinical['results'])
    require(GROUPS == ('Besga', 'COB', 'CLB') and source.SETS == ('planned', 'through_intake') and
            PAIRS == (('B', 'A'), ('E', 'B'), ('V', 'E'), ('V', 'R'), ('V', 'J')) and
            REPS == center_statistics.REPS, 'Changed roster of comparisons')
    proof = dict(source=signature, original=digest(result), checked=digest(check),
                 plan=digest(DOC), computation=digest(Path(rank.__file__)),
                 code=digest(Path(__file__)), draws=REPS, start=SEED)
    return proof, twin, old['summary'], clinical


def panel(y, scores, seed, reps=REPS):
    require(set(scores) == set(ARMS), 'Missing arm')
    w = center_statistics.counts(y, seed, reps)
    return {a+'-'+b:rank.paired(y, scores[a], scores[b], w) for a, b in PAIRS}


def check_result(block, former, previous=None):
    require(set(block) == {'-'.join(q) for q in PAIRS}, 'Unexpected rank comparison')
    for name, result in block.items():
        for metric, values in result['metrics'].items():
            estimate = former['contrasts'][name][metric]
            require(math.isclose(values['estimate'], estimate, rel_tol=0., abs_tol=2.e-12),
                    'Original rank endpoints changed')
            if previous is not None and metric == 'observed':
                ref = previous['contrasts'][name]['auroc']
                require(ref['total'] == REPS == result['draws'] and values['valid'] == ref['valid'] and
                        np.allclose(values['interval'], ref['ci'], rtol=0., atol=2.e-12),
                        'Earlier observed-pair interval changed')


def analyze(rows, cases, old, clinical):
    require(len(rows) == 281 and prior.flow(rows) == old['stages'] and
            prior.base.flow(rows) == clinical['flow'], 'Different intake counts')
    reports = {}
    for cohort in source.SETS:
        stats = {}
        for j, g in enumerate(GROUPS):
            record = cases[g]
            ids = [i for i, row in enumerate(rows) if row['origin']['center'] == g]
            require(record['ids'] == ids and
                    [rows[i]['origin']['y'] for i in ids] == record['y'].tolist(),
                    'Changed score order or diagnosis')
            mask = np.array([cohort == 'planned' or rows[i].get('stage') != 'intake' for i in ids])
            allowed = np.array([rows[i]['accepted'] for i in ids])
            z = {k:record['models'][k]['raw'] for k in ARMS}
            require(all(np.array_equal(np.isfinite(t), allowed) and not np.isinf(t).any()
                        for t in z.values()), 'Different availability by model')
            stats[g] = panel(record['y'][mask], {k:t[mask] for k, t in z.items()}, SEED+j)
        groups = {g:(g,) for g in GROUPS}
        groups.update(overall=GROUPS, brainlat=GROUPS[1:])
        values = {}
        for label, members in groups.items():
            part = {key:rank.aggregate(stats[g][key] for g in members) for key in stats[GROUPS[0]]}
            check_result(part, old['bounds'][cohort][label],
                         clinical['results'][label] if cohort == 'planned' else None)
            values[label] = part
        reports[cohort] = values
    return reports


def run(root):
    torch.set_num_threads(2)
    require(root.is_dir() and not root.is_symlink(), 'Unknown study folder')
    stamp, twin, old, clinical = receipt(root)
    runs = [prior.lock.verify(root, root / (prior.base.train.FOLDER+tail)) for tail in ('', '-repeat')]
    rows, a, b = prior.check.verify_pair(twin, *runs)
    output = []
    for trial, raw in zip(runs, (a, b), strict=True):
        prior.check.roster(rows, raw)
        cases = prior.base.assemble(rows, raw, trial[0]['calibrations'])
        output.append(analyze(rows, cases, old, clinical))
    require(output[0] == output[1] and stamp == receipt(root)[0], 'Different inputs or replay')
    folder = root / FOLDER
    require(not folder.is_symlink(), 'Invalid summary folder')
    private(folder)
    center_capture.store(folder / 'summary.json', dict(method=stamp, results=output[0], repeat_equal=True))
    print('Verified 50 paired comparisons for both runs with 10,000 draws per denominator.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    os.umask(0o077)
    run(p.parse_args().root)
