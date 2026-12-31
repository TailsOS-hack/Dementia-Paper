"""WHV-L17. Compare revised classifiers under identical failure denominators."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_report as clinical, center_statistics as stats,
                          competing_score as pilot, group_report as adaptive,
                          group_audit as earlier_check, reconciled_lock as seal)
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


OUT = seal.fit.OUT + '/results'
GROUPS = ('Besga','COB','CLB')
PAIRS = (('B','A'), ('E','B'), ('V','E'), ('E','J'), ('V','J'),
         ('AdaptiveE','E'), ('AdaptiveV','V'))
SEED = 170031
REPS = 10_000
RATES = ('zero_rule_sensitivity', 'zero_rule_specificity')
METRICS = ('coverage','auroc','age_rank','brier','balanced_accuracy',
           'balanced_rule_balanced_accuracy','zero_rule_balanced_accuracy','minimum')


def assessment(rows, raw, cuts, reps=REPS):
    seal.assignments(rows, raw)
    generator = np.random.Generator(np.random.PCG64(SEED))
    output, values = {}, {}
    for name in GROUPS:
        mask = str(7 ^ seal.design.group_key(name))
        ids = [i for i,r in enumerate(rows) if r['origin']['center'] == name]
        fold = cuts[mask]
        require(not set(ids).intersection(i for i,k in fold['source']), 'Held-out input in calibration')
        y = np.array([rows[i]['origin']['y'] for i in ids],int)
        age = np.array([rows[i]['origin']['age'] for i in ids],float)
        w = adaptive.draws(generator, y, reps)
        cells, detail = {}, {}
        for k in seal.ALL:
            decoded = clinical.decode([raw[i][mask].get(k) for i in ids], fold['models'][k])
            raw_valid = np.isfinite(decoded['raw'])
            rule, level = stats.decision(decoded,'zero')
            require(np.array_equal(raw_valid,[rows[i]['accepted'] for i in ids]) and
                    np.array_equal(rule >= level, decoded['raw'] >= 0),
                    'Changed support or raw-zero sign')
            cells[k], detail[k] = stats.assess(y, age, decoded, w)
        output[name] = dict(**stats.summarize(cells, PAIRS), detail=detail,
                            n=len(ids), ad=int(y.sum()), cn=int(len(y)-y.sum()))
        values[name] = cells
    overall = stats.average(values, GROUPS)
    for k in seal.ALL:
        overall[k]['minimum'] = np.min([values[g][k][r] for r in RATES for g in GROUPS],axis=0)
    output['overall'] = stats.summarize(overall, PAIRS)
    return output


def prior(root):
    original = pilot.previous(root)['results']
    d = root/adaptive.OUT
    receipt = read(d/'recheck.json')
    doc = read(d/'summary.json')
    require(receipt['source'] == digest(d/'summary.json') and
            receipt['verifier'] == digest(Path(earlier_check.__file__)) and
            doc['method'] == adaptive.identity(root) and doc['scores_equal'] and doc['rules_equal'] and
            doc['first']['results'] == doc['repeat']['results'], 'Unverified historical comparisons')
    return original, doc['first']['results']


def defined(table, method, metric):
    if metric == 'minimum':
        return min(table[g]['models'][method][k]['estimate'] for g in GROUPS for k in RATES)
    return table['overall']['models'][method][metric]['estimate']


def shift(original, amended):
    """Describe two dependent analyses. No independence assumption for refit changes."""
    values = {}
    for model in seal.ALL:
        source = original[int(model in seal.ADAPT)]
        data = {}
        for field in METRICS:
            a, b = (defined(v, model, field) for v in (source,amended))
            data[field] = dict(before=a, after=b, difference=None if None in (a,b) else b-a)
        values[model] = data
    return values


def identity(root):
    return dict(study='WHV-L17', evaluation=seal.identity(root), seed=SEED, reps=REPS,
                rules=[digest(seal.fit.folder(root,r)/'lock.json') for r in (False, True)],
                historical=[digest(root/pilot.CHECK),digest(root/adaptive.OUT/'recheck.json')],
                script=digest(Path(__file__)), dependencies={m.__name__:digest(Path(m.__file__))
                     for m in (clinical, stats, pilot, adaptive, earlier_check, seal)})


def run(root):
    torch.set_num_threads(2)
    out = root/OUT
    require(not out.is_symlink() and not out.parent.is_symlink(), 'Linked assessment')
    private(out)
    stamp = identity(root)
    rows, raw, cuts, _ = seal.verify(root)
    table = assessment(rows,raw,cuts)
    report = dict(method=stamp, updated=table, changes=shift(prior(root),table),
                  planned=len(rows), available=sum(r['accepted'] for r in rows))
    require(identity(root) == stamp, 'Changed analysis inputs')
    store(out/'summary.json',packed(report))
    print('Revised and historical comparisons recorded. Independent review required.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
