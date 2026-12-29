"""WHV-P5 protected evaluation of frozen complete-volume pooling rules."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit

from cortex import networks
from cortex.study import fit, freeze, paired_report as p2, paired_seal, paired_stats as stats
from cortex.study import paired_views, slice_weight as sw
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

REPORT = ('B', 'M', 'O', 'E')
CONTRASTS = (('O', 'M'), ('M', 'B'), ('O', 'B'), ('O', 'E'))


def load_pool(root, lock, arm, role):
    require(arm in sw.ARMS and role in range(-1, 4), 'Invalid arm or role')
    pair = () if role == -1 else (role,)
    models = []
    for seed in networks.SEEDS:
        key = sw.base.name(pair, seed)
        path = root/'slice-weighting'/arm/(key+'.pt')
        models.append(sw.load(path, arm, lock['fits'][arm][key]['weights']))
    record = lock['models'][arm]
    cal = record['refit'] if role < 0 else record['folds'][str(role)]['calibration']
    return models, cal


def load_uniform(root, pilot, nested, role):
    models = []
    require(role in range(-1, 4), 'Invalid prediction role')
    for seed in networks.SEEDS:
        key = ('refit' if role < 0 else f'fold{role}') + f'_{seed}'
        info = root/'run/B'/(key+'.json')
        path = info.with_suffix('.pt')
        require(digest(info) == pilot['arms']['B']['records'][key], 'Changed uniform record')
        rec = read(info)
        omit = np.flatnonzero(np.array(nested['roles']) == role).tolist()
        require(rec['excluded_ids'] == omit and rec['arm'] == 'B' and rec['seed'] == seed
                and rec['model_hash'] == digest(path), 'Wrong uniform weights or exclusions')
        net = networks.make_model('B')
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        models.append(net.eval())
    cal = (pilot['arms']['B']['calibration'] if role < 0 else
           nested['models']['B']['folds'][str(role)]['calibration'])
    return models, cal


def probability(raw, cal):
    array = np.asarray(raw, dtype=float)
    require(array.shape == (3,) and np.isfinite(array).all() and
            np.isfinite([cal[k] for k in ('slope', 'offset', 'threshold')]).all() and
            cal['slope'] > 0 and 0 <= cal['threshold'] <= 1, 'Invalid ensemble')
    return float(expit(cal['slope'] * array.mean() + cal['offset']))


def audit_weights(area, weight, planes, logit, occupied):
    """Check both the pooling guarantee and the exact linear readout."""
    a, w, logits = [np.asarray(v, dtype=float) for v in (area, weight, planes)]
    ok = np.asarray(occupied, dtype=bool)
    require(a.shape == w.shape == logits.shape == ok.shape == (64,) and
            np.isfinite([a, w, logits]).all() and np.isfinite(logit) and
            abs(a.sum() - 1.) <= 1.e-6 and abs(w.sum() - 1.) <= 1.e-6 and
            np.array_equal(w > 0, ok) and np.array_equal(a > 0, ok) and
            np.all(w >= 0) and np.all(a >= 0) and np.all(w >= sw.FLOOR * a),
            'Incomplete pooling support')
    error = abs(float(np.dot(w, logits)) - float(logit))
    require(error <= 1.e-5, 'Per-slice reconstruction failed')
    return dict(occupied=int(ok.sum()), effective=float(1. / np.dot(w, w)),
                nine=float(w[list(networks.SPARSE)].sum()),
                distance=float(np.abs(a - w).sum() * .5), floor=float((w[ok] / a[ok]).min()),
                error=error)


@torch.no_grad()
def score(pool, array, check=True):
    models, cal = pool
    x = torch.from_numpy(array[:2])[None]
    sw.validate_input(x)
    require(tuple(x.shape) == (1, 2, 64, 64, 64) and len(models) == 3,
            'Incorrect ensemble or input')
    use = (x[0, 1] > 0).any((-2, -1)).numpy()
    raw, fixed, report = [], [], []
    for model in models:
        z, weight, area, planes = model(x, capture=True)
        value = z.item()
        raw.append(value)
        if check:
            entry = audit_weights(area[0].numpy(), weight[0].numpy(), planes[0].numpy(), value, use)
            if model.arm == 'M':
                require(entry['distance'] == 0, 'Unexpected weighting in area model')
            report.append(entry)
            # Replace the pooling operation on this fitted encoder. Do not recalibrate.
            fmap = model.encoder(x[:, 0].reshape(64, 1, 64, 64))
            features = fmap.reshape(1, 64, networks.WIDTH, *fmap.shape[-2:]).mean((-1, -2))
            flat = model.fc((features * area.unsqueeze(-1)).sum(1)).item()
            require(abs(flat - float(torch.dot(planes[0], area[0]))) <= 1.e-5,
                    'Area intervention disagrees')
            fixed.append(flat)
    answer = dict(p=probability(raw, cal), raw=raw)
    if check:
        answer.update(area_p=probability(fixed, cal),
                      average={k:float(np.mean([r[k] for r in report]))
                               for k in ('occupied', 'effective', 'nine', 'distance')},
                      floor=min(r['floor'] for r in report),
                      max_error=max(r['error'] for r in report))
    return answer


def preserve(entry, archived, threshold):
    """Report single-case drift but do not replace a decision at a numerical tie."""
    original = float(archived)
    require(0 <= original <= 1 and abs(entry['p'] - original) <= 1.e-6,
            'Material change to stored score')
    return dict(error=abs(entry['p'] - original),
                changed=(entry['p'] >= threshold) != (original >= threshold))


def clinical_summary(y, people, reps=10000):
    y = np.asarray(y)
    require(len(y) == len(people) and set(y) == {0, 1}, 'Unpaired clinical data')
    groups = stats.draws(y, reps, seed=58753)
    result = dict(models={}, differences={}, pooling={})
    details, trends = {}, {}
    for arm in REPORT:
        scores = np.array([[v['levels'][level].get(arm) for level in p2.LEVELS]
                           for v in people], dtype=float)
        cuts = np.array([v['cutoffs'][arm] for v in people], dtype=float)
        require(np.isfinite(scores[:, 0]).all(), 'Unexpected clean failure')
        delta, average, hits = stats.score_changes(y, scores, cuts, groups)
        tab = {}
        for i, level in enumerate(p2.LEVELS):
            row = stats.details(y, scores[:, i], cuts)
            if i:
                row.update({k:stats.summarize(v[:, i - 1], groups) for k, v in delta.items()})
            tab[level] = row
        result['models'][arm] = dict(views=tab, average=average)
        details[arm] = (scores[:, 0], cuts)
        trends[arm] = (hits, delta)
        if arm in sw.ARMS:
            logs = [v['pooling'][arm] for v in people]
            mass = {k: stats.summarize([v['average'][k] for v in logs], groups)
                    for k in ('occupied', 'effective', 'distance', 'nine')}
            flat = np.array([v['area_p'] for v in logs])
            original = np.array([v['p'] for v in logs])
            mass.update(minimum_relative_weight=min(v['floor'] for v in logs),
                        max_reconstruction_error=max(v['max_error'] for v in logs),
                        area_substitution=stats.summarize(np.abs(flat - original), groups),
                        changes=int(np.sum((original >= cuts) != (flat >= cuts))))
            result['pooling'][arm] = mass
    for a, b in CONTRASTS:
        clean = stats.comparison(y, details[a], details[b], groups)
        difference = trends[a][0] - trends[b][0]
        drift = trends[a][1]['absolute'] - trends[b][1]['absolute']
        result['differences'][a+'_'+b] = dict(
            clean=clean, stressed=stats.summarize(difference[:, 1:].mean(1), groups, True),
            absolute_drift=stats.summarize(drift.mean(1), groups))
    return result


@torch.no_grad()
def clinical(root):
    torch.set_num_threads(4)
    out = root/'slice-weighting'
    lock = sw.check_receipt(root)
    pilot = freeze.verify_lock(root/'tensors', root/'run')
    nested = paired_seal.verify(root, root/'p2')
    base = read(root/'p2/results/summary.json')
    old = read(root/'report/validation.json')
    require(base['selection'] == digest(root/'p2/lock.json') and
            base['assessment'] == digest(root/'p2/assessment/index.json') and
            old['lock'] == digest(root/'run/lock.json'), 'Original study mismatch')
    info = paired_views.inspect(root, root/'p2', 'assessment')
    conditions = {(r['i'], r['view']): r for r in info}
    roster = fit.manifest(root/'tensors')
    require(len(conditions) == len(info) == 129, 'Stress count changed')
    models = {(a, role):load_pool(root, lock, a, role) for a in sw.ARMS for role in range(-1, 4)}
    uniform = {r:load_uniform(root, pilot, nested, r) for r in range(-1, 4)}
    spatial = {r:p2.load_models(root, root/'p2', nested, pilot, 'E', r) for r in range(-1, 4)}
    result = dict(failures=dict(Counter(t['failure'] for t in info if not t['accepted'])))
    records = {}
    for subset in ('train', 'val'):
        cases, checks, y = [], {a:[] for a in REPORT}, []
        rows = [(i,r) for i,r in enumerate(roster) if r['split'] == subset]
        for j, (i, r) in enumerate(rows):
            y.append(r['y'])
            role = lock['roles'][j] if subset == 'train' else -1
            current = {a:models[a,role] for a in sw.ARMS}
            cuts = {a:t[1]['threshold'] for a,t in current.items()}
            cuts.update(B=uniform[role][1]['threshold'], E=spatial[role].threshold)
            person = dict(i=i, role=role, cutoffs=cuts, levels={}, pooling={})
            for level, x in p2.features(root, root/'p2', i, r, conditions):
                table = person['levels'][level] = {}
                if x is None:
                    continue
                clean = level == 'clean'
                for arm in sw.ARMS:
                    item = score(current[arm], x, check=clean)
                    table[arm] = item['p']
                    if clean:
                        person['pooling'][arm] = item
                nets, cal = uniform[role]
                tensor = torch.from_numpy(x[:1])[None]
                table['B'] = probability([m(tensor).item() for m in nets], cal)
                table['E'] = float(spatial[role].predict(x)[0][0])
                if clean:
                    for arm in REPORT:
                        archive = lock if arm in sw.ARMS else nested
                        if role >= 0:
                            previous = archive['models'][arm]['probability'][j]
                            require(cuts[arm] == archive['models'][arm]['thresholds'][j],
                                    'Unexpected cutoff change')
                        elif arm in sw.ARMS:
                            continue
                        else:
                            previous = old['models'][arm]['probabilities'][j]
                        checks[arm].append(preserve({'p':table[arm]}, previous, cuts[arm]))
                        table[arm] = previous
            cases.append(person)
        records[subset] = cases
        metrics = result[subset] = clinical_summary(y, cases)
        metrics['single_volume_replay'] = {a:dict(number=len(v), changed=sum(e['changed'] for e in v),
                maximum=max((e['error'] for e in v),default=None)) for a,v in checks.items()}
        expected = base['summary']['internal' if subset=='train' else 'historical_validation']
        for level, entry in metrics['models']['E']['views'].items():
            old_view = expected['arms']['E']['views'][level]
            require(all(entry[k] == old_view[k] for k in ('n','correct','tp','tn','scored')),
                    'E reference comparison changed')
    sw.verify(root)
    write_json(out/'clinical-private.json', records)
    write_json(out/'clinical.json', dict(selection=digest(out/'lock.json'), assessment=base['assessment'],
               evidence=digest(out/'clinical-private.json'), summary=result))
    print('P5 clinical development assessment completed. No change to E.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    clinical(parser.parse_args().root)
