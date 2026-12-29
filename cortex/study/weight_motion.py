"""WHV-P5 paired motion check on the original R2 cache. No clinical labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from cortex.study import attribution, motion_report, motion_score, motion_transfer, quality_holdout
from cortex.study import slice_weight as sw, weight_eval as scoring
from cortex.study.cache import write_json
from cortex.study.motion_fetch import CONDITIONS
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def matched(cases, cuts, condition):
    require(condition in CONDITIONS[1:] and set(cuts) == set(sw.ARMS) and
            all(0 <= v <= 1 for v in cuts.values()), 'Unexpected cutoff or motion condition')
    people = defaultdict(dict)
    for row in cases:
        exams = people[row['participant']]
        label = row['condition']
        require(label in CONDITIONS and label not in exams, 'Unexpected or duplicate examination')
        scores = row.get('scores')
        require(scores is None or (set(scores) == set(sw.ARMS) and
                all(0 <= v <= 1 for v in scores.values())), 'Unmatched model scores')
        exams[label] = scores
    missing = Counter()
    pairs = []
    for _, visits in sorted(people.items()):
        require(CONDITIONS[0] in visits, 'Standard acquisition missing')
        first = visits[CONDITIONS[0]]
        if condition not in visits:
            missing['no_acquisition'] += 1
        elif first is None or visits[condition] is None:
            missing['both_failed' if first is None and visits[condition] is None else
                    'standard_failed' if first is None else 'motion_failed'] += 1
        else:
            pairs.append((first, visits[condition]))
    result = dict(people=len(people), paired=len(pairs), missing=dict(missing), models={},
                  change=None, flip_difference=None)
    if not pairs:
        return result
    drift, flip = {}, {}
    for arm in sw.ARMS:
        a, b = np.array([(p[arm], q[arm]) for p, q in pairs], dtype=float).T
        u, v = a >= cuts[arm], b >= cuts[arm]
        drift[arm] = np.abs(b - a)
        flip[arm] = (u != v).astype(float)
        result['models'][arm] = dict(
            standard=attribution.summary(a), altered=attribution.summary(b),
            signed=attribution.summary(b-a), absolute=attribution.summary(drift[arm]),
            changed=int((u != v).sum()), high_before=int(u.sum()), high_after=int(v.sum()),
            flipped=attribution.summary(flip[arm]))
    result['change'] = attribution.summary(drift['O'] - drift['M'])
    result['flip_difference'] = attribution.summary(flip['O'] - flip['M'])
    return result


def decision(clinical, transfer):
    effect = clinical['differences']['O_M']
    o, m = (clinical['models'][a] for a in ('O', 'M'))
    estimate = effect['clean']['balanced']['ci']
    au, ref = [r['views']['clean']['auroc'] for r in (o, m)]
    drift = transfer['change']
    criteria = dict(
        positive=estimate is not None and estimate[0] > 0,
        coverage=all(v['scored'] >= m['views'][k]['scored'] for k, v in o['views'].items()),
        stressed=effect['stressed']['mean'] is not None and effect['stressed']['mean'] >= 0,
        discrimination=au is not None and ref is not None and au >= ref,
        both_classes=all(not v['collapsed'] for v in o['views'].values()),
        motion=drift is not None and drift['n'] > 1 and drift['mean'] is not None and drift['mean'] <= 0)
    return dict(criteria=criteria, recommend_fresh_test=all(criteria.values()))


def evaluate(root):
    torch.set_num_threads(4)
    folder = root/'motion-scores'
    out = root/'slice-weighting'
    lock = sw.check_receipt(root)
    clinical = read(out/'clinical.json')
    idx = read(folder/'index.json')
    report = read(root/'motion-comparison/summary.json')
    require(clinical['selection'] == digest(out/'lock.json') and
            clinical['evidence'] == digest(out/'clinical-private.json') and
            clinical['assessment'] == digest(root/'p2/assessment/index.json') and
            report['method']['input'] == digest(folder/'index.json') and
            report['method']['code'] == digest(Path(motion_report.__file__)) and
            idx['method'] == motion_score.signature(root) and len(idx['rows']) == 436,
            'Inconsistent clinical or R2 record')
    models = {arm:scoring.load_pool(root, lock, arm, -1) for arm in sw.ARMS}
    cuts = {a:p[1]['threshold'] for a,p in models.items()}
    cases = []
    for i, (row, key) in enumerate(zip(idx['rows'], quality_holdout.audit(root), strict=True)):
        require(row['digest'] == key['digest'] and row['i'] == i and read(folder/f'{i:03}.json') == row,
                'Unmatched R2 acquisition')
        item = dict(participant=key['participant'], condition=key['condition'], i=i)
        if row['explained']:
            data = motion_transfer.archive(folder, row)
            item['scores'] = {a:scoring.score(model, data, check=False)['p'] for a, model in models.items()}
        else:
            item.update(failure=row['failure'], stage=row['stage'])
        cases.append(item)
        if len(cases) % 25 == 0:
            print('P5 motion', len(cases), '/', len(idx['rows']), flush=True)
    summary = dict(scored=sum('scores' in row for row in cases), n=len(cases), cutoffs=cuts,
                   failures=dict(Counter(row['failure'] for row in cases if 'failure' in row)))
    for condition in CONDITIONS[1:]:
        summary[condition] = matched(cases, cuts, condition)
        require(summary[condition]['people'] == 148, 'Dropped participants')
    summary['decision'] = decision(clinical['summary']['train'], summary[CONDITIONS[-1]])
    sw.verify(root)
    write_json(out/'motion-private.json', cases)
    write_json(out/'motion.json', dict(selection=digest(out/'lock.json'), method=sw.VERSION,
               clinical=digest(out/'clinical.json'), input=digest(folder/'index.json'),
               evidence=digest(out/'motion-private.json'), summary=summary))
    print('P5 paired motion check complete. Research evidence only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    evaluate(parser.parse_args().root)
