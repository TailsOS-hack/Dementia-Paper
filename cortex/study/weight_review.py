"""Post hoc check of WHV-P5 decision counts and finite bootstrap distributions.

Do not replace the original estimates, draws, decisions or model locks.
No individual score, index or cutoff is written by this program.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from math import isclose, isfinite, tanh
from pathlib import Path
from statistics import mean

import numpy as np

from cortex.study import fit, paired_seal, slice_weight, weight_eval
from cortex.study.cache import write_json
from cortex.study.overlap import read
from cortex.study.paired_finite import exact_difference
from cortex.study.prepare import digest, require


LEVELS = ('clean', 'field', 'resolution', 'motion')
ARMS = ('B', 'M', 'O', 'E')


def same(a, b):
    require(isclose(a, b, abs_tol=1e-12, rel_tol=1e-12), 'Aggregate mismatch')


def check_calibration(item, cal, cutoff, original):
    """Check saved single-input outputs separately from original batched scores."""
    raw = item['raw']
    require(len(raw) == 3 and all(map(isfinite, raw)) and
            all(isfinite(cal[k]) for k in ('threshold', 'offset', 'slope')) and
            cal['slope'] > 0 and cutoff == cal['threshold'] and
            0 <= cutoff <= 1 and 0 <= original <= 1, 'Unexpected calibration record')
    z = cal['slope'] * mean(raw) + cal['offset']
    require(isfinite(z), 'Invalid calibrated logit')
    same(item['p'], .5 + .5 * tanh(z/2))
    require(abs(item['p']-original) <= 1e-6, 'Original and recomputed score diverge')
    return abs(item['p']-original), int((item['p']>=cutoff)!=(original>=cutoff))


def validate(y, p, cut, t):
    """Independent class counts, pairwise ordering, AP by counting at each case."""
    require(len(y) == len(p) == len(cut) == t['n'] == t['scored'] and set(y) == {0, 1},
            'Audit requires the complete observed two-class table')
    require(all(isfinite(x) and 0 <= x <= 1 for column in (p, cut) for x in column) and
            sorted(set(cut)) == t['cutoffs'], 'Invalid or changed scores or thresholds')
    rows = list(zip(y, p, cut, strict=True))
    bins = Counter((label, v >= c) for label, v, c in rows)
    for k, cell in zip(('tn', 'fp', 'fn', 'tp'), product((0, 1), repeat=2), strict=True):
        require(t[k] == bins[cell], 'Class count mismatch')
    ad = [v for label, v, _ in rows if label]
    cn = [v for label, v, _ in rows if not label]
    require((t['ad'], t['cn']) == (len(ad), len(cn)), 'Changed reference count')
    same(t['sensitivity'], t['tp']/len(ad))
    same(t['specificity'], t['tn']/len(cn))
    same(t['balanced_accuracy'], (t['sensitivity']+t['specificity'])/2)
    same(t['auroc'], mean((a>b)+.5*(a==b) for a,b in product(ad,cn)))
    same(t['auprc'], mean(sum(s>=v for s in ad)/sum(s>=v for s in p) for v in ad))
    same(t['brier'], mean((v-label)**2 for label,v,_ in rows))
    return [int((v>=c)==label) for label,v,c in rows]


def multiplicity_draws(y):
    """Same PCG64 draws, grouped into counts per participant before averaging."""
    rng = np.random.Generator(np.random.PCG64(58753))
    counts = []
    for label in (0, 1):
        idx = [j for j,x in enumerate(y) if x==label]
        samples = rng.choice(idx, size=(10000, len(idx)), replace=True)
        counts.append(np.stack([(samples == j).sum(1) for j in idx], axis=1))
        require((counts[-1].sum(1)==len(idx)).all(), 'Incomplete bootstrap')
    return counts


def verify_difference(y, delta, n, summary, counts):
    strata = [[d for k,d in zip(y,delta,strict=True) if k==label] for label in (0,1)]
    theory = exact_difference(*strata, views=n)
    same(summary['mean'], float(theory['point']))
    require(summary['valid_resamples']==10000 and summary['n']==len(y) and summary['missing']==0,
            'Original bootstrap incomplete')
    groups = []
    for matrix, values in zip(counts, strata, strict=True):
        sums = (matrix * np.asarray(values, dtype=np.int64)).sum(axis=1)
        groups.append(sums/(2*n*len(values)))
    ordered = sorted((groups[0]+groups[1]).tolist())
    # Linear 2.5% and 97.5% quantiles of 10,000 ordered observations.
    interval = [(ordered[249]+39*ordered[250])/40, (39*ordered[9749]+ordered[9750])/40]
    for a,b in zip(interval, summary['ci'], strict=True):
        same(a,b)
    return dict(conditional=[float(theory[k]) for k in ('low','high')],
                observed=float(theory['point']), simulated=summary['ci'],
                support=theory['support'], possible=theory['draws'])


def check_groups(y, people, summary):
    require(set(summary['models'])==set(ARMS) and
            all(set(r['levels'])==set(LEVELS) and set(r['cutoffs'])==set(ARMS) and
                all(set(r['levels'][l])==set(ARMS) for l in LEVELS) for r in people),
            'Incomplete arm or condition coverage')
    hits = {}
    for arm in ARMS:
        cut = [u['cutoffs'][arm] for u in people]
        for l in LEVELS:
            scores = [u['levels'][l][arm] for u in people]
            t = summary['models'][arm]['views'][l]
            hits[arm,l] = validate(y, scores, cut, t)
            if l!='clean':
                original = [u['levels']['clean'][arm] for u in people]
                same(t['absolute']['mean'], mean(abs(a-b) for a,b in zip(scores,original)))
                same(t['shift']['mean'], mean(a-b for a,b in zip(scores,original)))
                same(t['switch']['mean'], mean((a>=c)!=(b>=c) for a,b,c in zip(scores,original,cut)))
    counts = multiplicity_draws(y)
    results = {}
    for a,b in weight_eval.CONTRASTS:
        label = a+'_'+b
        target = summary['differences'][label]
        clean = [u-v for u,v in zip(hits[a,'clean'], hits[b,'clean'], strict=True)]
        require(clean.count(1)==target['clean']['gained'] and clean.count(-1)==target['clean']['lost'],
                'Different paired decisions')
        stressed = [sum(hits[a,l][j]-hits[b,l][j] for l in LEVELS[1:]) for j in range(len(y))]
        results[label] = dict(clean=verify_difference(y, clean, 1, target['clean']['balanced'], counts),
                              altered=verify_difference(y, stressed, 3, target['stressed'], counts))
    return results


def review(root):
    folder = root/'slice-weighting'
    receipt = root/'reproduction-checks/slice-weighting.json'
    lock = slice_weight.check_receipt(root)
    training = read(receipt)
    clinical = read(folder/'clinical.json')
    require(training['selections'][0] == digest(folder/'lock.json') == clinical['selection']
            and training['checkpoints']==66 and len(training['selections'])==2 and
            clinical['evidence']==digest(folder/'clinical-private.json') and
            clinical['assessment']==digest(root/'p2/assessment/index.json'), 'Missing P5 or P2 checks')
    people = read(folder/'clinical-private.json')
    roster = fit.manifest(root/'tensors')
    earlier = paired_seal.verify(root,root/'p2')
    old = read(root/'report/validation.json')
    original = read(root/'run/lock.json')['arms']
    require(old['lock']==digest(root/'run/lock.json'), 'Invalid historical model identity')
    results = {}
    for group in ('train','val'):
        rows = people[group]
        indices = [i for i,r in enumerate(roster) if r['split']==group]
        require(indices == [r['i'] for r in rows], 'Roster changed')
        recalculated = {k:[] for k in slice_weight.ARMS}
        for j,row in enumerate(rows):
            require(row['role']==(lock['roles'][j] if group=='train' else -1), 'Fold differs')
            for arm in ARMS:
                score = row['levels']['clean'][arm]
                if group=='train':
                    model = (lock if arm in slice_weight.ARMS else earlier)['models'][arm]
                    require(score==model['probability'][j] and
                            row['cutoffs'][arm]==model['thresholds'][j], 'Nested score or cutoff changed')
                elif arm in slice_weight.ARMS:
                    require(score==row['pooling'][arm]['p'] and
                            row['cutoffs'][arm]==lock['models'][arm]['refit']['threshold'],
                            'Reused-sample pooling input changed')
                else:
                    require(score==old['models'][arm]['probabilities'][j] and
                            row['cutoffs'][arm]==original[arm]['calibration']['threshold'],
                            'Reused-sample reference changed')
                if arm in slice_weight.ARMS:
                    model = lock['models'][arm]
                    cal = (model['refit'] if group=='val' else
                           model['folds'][str(row['role'])]['calibration'])
                    entry = check_calibration(row['pooling'][arm],cal,row['cutoffs'][arm],score)
                    recalculated[arm].append(entry)
        if group=='train':
            for k,values in recalculated.items():
                replay = clinical['summary'][group]['single_volume_replay'][k]
                require((max(v[0] for v in values),sum(v[1] for v in values),len(values)) ==
                        (replay['maximum'],replay['changed'],replay['number']),
                        'Single-record replay differs')
        results[group] = check_groups([roster[i]['y'] for i in indices], rows, clinical['summary'][group])
    out = dict(version='WHV-P5 conditional audit', clinical=digest(folder/'clinical.json'),
               repetition=digest(receipt), results=results)
    path = folder/'finite-check.json'
    if path.exists():
        require(read(path)==out,'Previous audit differs')
    else:
        write_json(path,out)
    print('Checked all 688 recorded scores in 32 cells and 16 paired intervals.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    review(parser.parse_args().root)
