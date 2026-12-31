"""WHV-L17. Verify the revised analysis using separate numerical calculations."""
from __future__ import annotations

import argparse
from math import fsum, isfinite, tanh
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_audit as audit, group_audit as adaptive,
                          reconciled_history as history, reconciled_lock as seal,
                          reconciled_report as report, reconciled_train as training)
from cortex.study.brainlat_release import packed, store
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


ARMS = ('A','B','E','V','J','AdaptiveE','AdaptiveV')
CONTRASTS = ('B-A','E-B','V-E','E-J','V-J','AdaptiveE-E','AdaptiveV-V')
SOURCES = ('Besga','COB','CLB')


def calibration(rows, raw, cuts):
    accepted = 0
    require(set(cuts) == {'3','5','6','7'}, 'Calibration subsets incomplete')
    for name, cell in cuts.items():
        mask = int(name)
        pairs = [[i,mask-b] for i,r in enumerate(rows) if mask & (b:=history.BITS[r['origin']['center']])]
        require(cell['mask'] == mask and cell['source'] == pairs and set(cell['models']) == set(ARMS),
                'Calibration source mismatch')
        labels = [rows[i]['origin']['y'] for i,k in pairs]
        for arm, specs in cell['models'].items():
            values = [audit.scores(raw[i][str(k)].get(arm),specs) for i,k in pairs]
            selected = [(z,y) for (z,p),y in zip(values,labels,strict=True) if isfinite(z)]
            hard, second = audit.operating(labels,[p for z,p in values])
            require([specs[k] for k in ('n','ad','available','positive_available')] ==
                    [len(pairs),sum(labels),len(selected),sum(y for _,y in selected)] and
                    (hard,second) == (specs['threshold'],specs['balanced']),
                    'Population or calibration threshold changed')
            if specs['slope'] is None:
                require(specs['offset'] is hard is second is None and specs['failure'],
                        'Incomplete failure reason')
            else:
                z,y = zip(*selected,strict=True)
                audit.certificate(z,y,specs['slope'],specs['offset'])
                require(specs['bounded'] == (specs['slope'] <= .0100001) and
                        specs['failure'] == (None if hard is not None else 'infeasible threshold'),
                        'Calibration bounds incorrect')
            accepted += 1
    return accepted


def check_entries(blocks, table):
    require(set(blocks) == set(table['models']) == set(ARMS) and
            set(table['contrasts']) == set(CONTRASTS), 'Models or contrasts mismatch')
    count = 0
    for key in (*ARMS, *CONTRASTS):
        if key in blocks:
            series = blocks[key]
            entries = table['models'][key]
        else:
            left, right = key.split('-')
            series = {k:v-blocks[right][k] for k,v in blocks[left].items()}
            entries = table['contrasts'][key]
        require(set(series) == set(entries), 'Metrics mismatch')
        for name, v in series.items():
            audit.summary(v,entries[name])
            count += 1
    return count


def statistics(rows, raw, cuts, table, reps=10_000):
    rng = np.random.Generator(np.random.PCG64(170031))
    require(set(table) == {*SOURCES,'overall'}, 'Changed assessment groups')
    checked = 0
    sources = []
    for source in SOURCES:
        mask = str(7-history.BITS[source])
        group = table[source]
        indices = [i for i,r in enumerate(rows) if r['origin']['center'] == source]
        y = np.asarray([rows[i]['origin']['y'] for i in indices],int)
        age = np.asarray([rows[i]['origin']['age'] for i in indices],float)
        require([group[k] for k in ('n','ad','cn')] == [len(y),int(sum(y)),len(y)-int(sum(y))] and
                set(group['detail']) == set(ARMS), 'Cases or controls lost')
        draws = adaptive.resample(rng,y,reps)
        models = {}
        for arm in ARMS:
            policy = cuts[mask]['models'][arm]
            z,p = np.asarray([audit.scores(raw[i][mask].get(arm),policy) for i in indices],float).T
            require(np.array_equal(np.isfinite(z),[rows[i]['accepted'] for i in indices]),
                    'Score assigned to unsupported image')
            metrics = audit.metrics(y,age,draws,z,p,policy,group['detail'][arm])
            for label,field in ((0,'zero_rule_specificity'),(1,'zero_rule_sensitivity')):
                correct = np.isfinite(z) & (y == label) & ((z >= 0) == label)
                require(np.array_equal(draws[correct].sum(0)/sum(y == label),metrics[field]),
                        'Raw sign or denominator mismatch')
            models[arm] = metrics
        checked += check_entries(models, group)
        sources.append(models)
    combined = {}
    for arm in ARMS:
        fields = {k:sum(group[arm][k] for group in sources)/3 for k in sources[0][arm]}
        worst = np.ones(reps+1)
        for source in sources:
            for key in ('zero_rule_sensitivity','zero_rule_specificity'):
                worst = np.minimum(worst,source[arm][key])
        combined[arm] = dict(**fields,minimum=worst)
    return checked + check_entries(combined,table['overall'])


def shift(previous, table, changes):
    required = {'coverage','auroc','age_rank','brier','balanced_accuracy','balanced_rule_balanced_accuracy',
                'zero_rule_balanced_accuracy','minimum'}
    require(set(changes) == set(ARMS), 'Historical comparison is incomplete')
    for arm, record in changes.items():
        require(set(record) == required, 'Missing sensitivity comparison')
        before = previous[1] if arm.startswith('Adaptive') else previous[0]
        for name, row in record.items():
            pair = []
            for group in (before, table):
                if name == 'minimum':
                    values = [group[c]['detail'][arm]['zero'][k] for c in SOURCES
                              for k in ('sensitivity','specificity')]
                    value = min(values)
                else:
                    values = [group[c]['models'][arm][name]['estimate'] for c in SOURCES]
                    value = None if None in values else fsum(values)/3
                pair.append(value)
            for k,x in zip(('before','after','difference'),[*pair,None if None in pair else pair[1]-pair[0]],
                           strict=True):
                audit.equal(row[k], x)
    return sum(map(len,changes.values()))


def regional(r, coefficients):
    a,_,lateral,hippo,horn,amygdala,_,_ = r['ratios']
    inputs = (-hippo,-amygdala,-a,lateral,horn/max(horn+hippo,1e-6))
    z = [2*tanh((v-m)/(2*s)) for v,m,s in
         zip(inputs,coefficients['mean'],coefficients['spread'],strict=True)]
    b = coefficients['coef']
    return fsum([b[-1]]+[x*w for x,w in zip(z,b[:-1],strict=True)])


@torch.no_grad()
def networks(root, rows, raw, proof, repeat):
    directory = training.folder(root, repeat)
    models = {}
    for mask in range(1,7):
        models[str(mask)] = {}
        for name in ARMS:
            if name == 'J':
                continue
            family = 'adaptive' if name.startswith('Adaptive') else 'fixed'
            states = []
            for seed in (101,307,809):
                k = f'{mask}-{name[-1]}-{seed}'
                f = directory/family/(k+'.pt')
                require(digest(f) == proof['models'][family]['fits'][k]['weights'], 'Changed model')
                model = training.base.nets.model(name[-1])
                model.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
                states.append(model.eval())
            models[str(mask)][name] = states
    control = read(directory/'regional.json')
    total = count = 0
    for i,(record,scores) in enumerate(zip(rows,raw,strict=True)):
        bit = history.BITS[record['origin']['center']]
        require(set(scores) == {str(k) for k in range(1,7) if k & bit == 0},
                'Self-prediction in revised scores')
        if not record['accepted']:
            require(all(b == {} for b in scores.values()), 'Rejected case carries scores')
            continue
        path = root/'center-development'/f'{i:03}.npy'
        require(digest(path) == record['tensor'], 'Unverified numerical input')
        x = torch.from_numpy(np.load(path,allow_pickle=False))[None]
        for mask, slot in scores.items():
            require(set(slot) == set(ARMS) and len(slot['J']) == 1, 'Incomplete model comparison')
            audit.equal(regional(record,control[mask]['model']),slot['J'][0])
            count += 1
            for name, objects in models[mask].items():
                array = x[:,:1] if name in ('A','B') else x
                require([float(m(array).item()) for m in objects] == slot[name],
                        'Constituent output changed')
                total += len(objects)
        if (i+1)%30 == 0:
            print('L17 · independent replay',int(repeat)+1,i+1,'of',len(rows),flush=True)
    require(count == sum(r['accepted'] for r in rows)*3 and total == count*18,
            'Incomplete replay')
    return dict(outputs=total, controls=count)


def verify(root):
    torch.set_num_threads(2)
    out = root/report.OUT
    stamp = digest(out/'summary.json')
    doc = read(out/'summary.json')
    rows, raw, cuts, proofs = seal.verify(root)
    require(doc['method'] == report.identity(root) and doc['planned'] == len(rows) == 281 and
            doc['available'] == sum(r['accepted'] for r in rows), 'Study inputs changed')
    n = calibration(rows,raw,cuts)
    estimates = statistics(rows,raw,cuts,doc['updated'])
    shifts = shift(report.prior(root),doc['updated'],doc['changes'])
    replay = [networks(root,rows,raw,p,bool(i)) for i,p in enumerate(proofs)]
    require(stamp == digest(out/'summary.json') and replay[0] == replay[1] and n == 28,
            'Assessment changed during audit')
    store(out/'recheck.json',packed(dict(source=stamp, verifier=digest(Path(__file__)),
          calculations=digest(Path(audit.__file__)), resampling=digest(Path(adaptive.__file__)),
          estimates=estimates, shifts=shifts, rules=n, scores=replay)))
    print('Verified revised scores, calibrations, intervals and descriptive changes.')


def validated(root):
    d = root/report.OUT
    record = read(d/'recheck.json')
    require(record['source'] == digest(d/'summary.json') and
            record['verifier'] == digest(Path(__file__)) and
            record['calculations'] == digest(Path(audit.__file__)) and
            record['resampling'] == digest(Path(adaptive.__file__)) and
            read(d/'summary.json')['method'] == report.identity(root), 'Assessment not verified')
    return digest(d/'recheck.json')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    verify(cli.parse_args().root)
