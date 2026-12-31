"""WHV-L15. Replay the installed P1 E rule. No model selection or fitting."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex import inference, networks
from cortex.study import (brainlat_prepare as prep, center_train as train,
                          competing_prepare as volumes, competing_release as group,
                          competing_statistics as stats, freeze, quarantine, center_audit, center_report,
                          center_statistics)
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


OUT = 'competing-scores'
PRIOR = 'center-training/results/clinical.json'
CHECK = 'center-training/results/recheck.json'
EXPECTED = {('COB', 'AD'): 22, ('COB', 'CN'): 45, ('CLB', 'AD'): 107, ('CLB', 'CN'): 75,
            ('COB', 'FTD'): 80, ('CLB', 'FTD'): 35}


def model(root):
    lock = freeze.verify_lock(root/'tensors', root/'run')
    require(lock['candidate'] == 'E' and digest(root/'run/lock.json') ==
            (root/'selection.sha256').read_text().strip(), 'Incorrect P1 reference')
    frozen = lock['arms']['E']
    m = inference.Ensemble.load(root/'run/frozen/E.pt', frozen['sha256'])
    require(m.arm == 'E' and len(m.models) == 3 and
            all(getattr(m, k) == frozen['calibration'][k] for k in ('slope','offset','threshold')),
            'Incorrect installed decision rule')
    return m


def signature(root):
    return dict(study='WHV-L15', plan=digest(group.PLAN), pilot=digest(root/'run/lock.json'),
                other=digest(root/volumes.OUT/'index.json'), original=digest(root/prep.INPUT/'index.json'),
                previous=digest(root/PRIOR), previous_audit=digest(root/CHECK),
                integrity=quarantine.signature(root), program=digest(Path(__file__)),
                modules={m.__name__: digest(Path(m.__file__)) for m in
                         (group, volumes, stats, prep, train, networks, inference, freeze)})


def sources(root):
    third = volumes.records(root)
    rows = []
    for r, (meta, _) in zip(third, group.validate(root), strict=True):
        require(r['i'] == meta['index'] and meta['center'] == r['origin']['center'],
                'Competing source changed')
        rows.append(('FTD', meta, r))
    old = group.src.roster(root/group.SOURCE)
    for r in quarantine.records(root):
        o = r['origin']
        if o['center'] == 'Besga':
            continue
        meta = old[o['index']]
        require(all(o[k] == meta[k] for k in ('center', 'age', 'sex', 'index', 'y')),
                'Unlinked comparison')
        rows.append(('AD' if o['y'] else 'CN', meta, r))
    require(len(rows) == sum(EXPECTED.values()), 'Wrong planned population')
    return rows


def predict(network, x):
    explanation = network.explain(x)
    p, raw = network.predict(x)
    value = float(p[0])
    err = max(abs(value-explanation.probability), explanation.error,
              float(np.max(np.abs(raw[0]-explanation.raw))))
    require(raw.shape == (1, 3) and np.isfinite(raw).all() and 0 <= value <= 1 and
            err <= 1e-6 and explanation.called_ad == (value >= network.threshold),
            'Invalid matched model output')
    return dict(p=value, call=value >= network.threshold, raw=raw[0].tolist(), error=err)


def previous(root):
    check = read(root/CHECK)
    prior = read(root/PRIOR)
    meta = prior['method']
    require(check['source'] == digest(root/PRIOR) and check['method'] == meta and
            check['code'] == digest(Path(center_audit.__file__)) and
            meta['pilot'] == digest(root/'run/lock.json') and
            meta['code'] == digest(Path(center_report.__file__)) and
            meta['statistics'] == digest(Path(center_statistics.__file__)) and
            meta['lock'] == digest(root/'center-training/lock.json') and
            check['records'] == 281 and check['benchmark_scores'] == 226 and
            check['verified_summaries'] == 5014, 'Unverified historical P1 comparison')
    return prior


def compare(summary, earlier, cutoff, losses):
    for c in stats.CENTERS:
        rule = earlier['results'][c]['detail']['P1']['threshold']
        require(rule['threshold'] == cutoff, 'Incorrect reference cutoff')
        for label, positive, negative in [('AD', 'tp', 'fn'), ('CN', 'fp', 'tn')]:
            now = summary['centers'][c]['groups'][label]
            n = rule[label.lower()]
            missing = rule[label.lower()+'_failures']
            loss = losses[c, label]
            require(type(loss) is int and loss >= 0 and
                    n == EXPECTED[c, label] == now['planned'] and
                    n == rule[positive]+rule[negative]+missing and
                    now['missing'] == missing+loss and
                    0 <= now['flagged'] <= rule[positive] and 0 <= now['below'] <= rule[negative] and
                    now['flagged']+now['below']+now['missing'] == n,
                    'Change exceeds the reviewed exclusions')


def run(root):
    torch.set_num_threads(2)
    network = model(root)
    source = sources(root)
    method = signature(root)
    out = root/OUT
    require(not out.is_symlink(), 'Linked outputs')
    private(out)
    store(out/'method.json', packed(method))
    rows = []
    for i, (kind, meta, r) in enumerate(source):
        static = dict(key=meta['archive'], center=meta['center'], sex=meta['sex'], age=meta['age'],
                      group=kind, accepted=r['accepted'], tensor=r.get('tensor'))
        path = out/f'{i:03}.json'
        require(not path.is_symlink(), 'Linked model result')
        if not path.exists():
            if r['accepted']:
                x = (volumes if kind == 'FTD' else train).tensor(root, r)
                response = predict(network, x)
            else:
                response = dict(p=None, call=None, raw=None, error=None)
            store(path, packed(dict(**static, **response)))
        row = read(path)
        require(all(row[k] == v for k, v in static.items()), 'Changed input or metadata')
        rows.append(row)
        if (i+1) % 20 == 0 or i+1 == len(source):
            print('L15 · fixed model replay', i+1, 'of', len(source), flush=True)
    summary = stats.summarize(rows, network.threshold, EXPECTED)
    removed = quarantine.losses([r for kind, _, r in source if kind != 'FTD'])
    compare(summary, previous(root), network.threshold, removed)
    require(signature(root) == method, 'Method drift')
    payload = dict(method=method, cutoff=network.threshold, summary=summary,
                   hashes=[digest(out/f'{i:03}.json') for i in range(len(rows))])
    store(out/'summary.json', packed(payload))
    print('Completed P1 replay. Independent verification required.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    run(cli.parse_args().root)
