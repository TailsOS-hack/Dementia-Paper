"""WHV-E3. Fixed P1 candidate on original training and reused validation tensors.

Use final weights for all participants. Training inputs here are in sample.
The controller cannot inspect any external test data or influence selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
import torch

from cortex import geometry, inference, intervention as e, map_comparison as maps, networks
from cortex.study import attribution, fit, freeze
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

FOLDER = 'interventions'
PLAN = Path(__file__).resolve().parents[2]/'docs/whole-volume/map-intervention.md'
RESAMPLES = 10_000
BOOT = 390803
MODULES = (geometry, inference, e, maps, networks, fit, freeze, attribution)
SPLITS = ('train', 'val')


def signature(root):
    source, run = root/'tensors', root/'run'
    lock = freeze.verify_lock(source, run)
    prior = read(root/'report/validation.json')
    fingerprint = digest(run/'lock.json')
    require(fingerprint == prior['lock'] == (root/'selection.sha256').read_text().strip()
            and lock['candidate'] == prior['candidate'] == 'E' and lock['n']==32 and
            tuple(networks.SEEDS)==(101,307,809), 'Unexpected locked model')
    return dict(version='WHV-E3', plan=digest(PLAN), protocol=digest(Path(__file__)),
                lock=fingerprint, model=lock['arms']['E']['sha256'],
                data=digest(source/'index.json'), validation=digest(root/'report/validation.json'),
                software=[str(torch.__version__), str(np.__version__), str(scipy.__version__)],
                modules={m.__name__:digest(Path(m.__file__)) for m in MODULES},
                calibration=lock['arms']['E']['calibration'], threads=4, draws=RESAMPLES,
                bootstrap=BOOT, selection=e.SEED)


def setup(root):
    torch.set_num_threads(4)
    method = signature(root)
    rows = fit.manifest(root/'tensors')
    net = inference.Ensemble.load(root/'run/frozen/E.pt', method['model'])
    cal = method['calibration']
    require(net.arm=='E' and len(net.models)==3 and
            (net.slope, net.offset, net.threshold)==(cal['slope'], cal['offset'], cal['threshold']),
            'Unexpected scoring configuration')
    prior = read(root/'report/validation.json')['models']['E']
    require(all(len(prior[k])==11 for k in ('probabilities', 'logits', 'explanation')),
            'Wrong comparison records')
    return method, rows, net, prior


def tensor(root, i, row):
    with fit.load_array(root/'tensors', i, row) as f:
        require(str(f['source'])==row['cache'] and str(f['version'])==digest(Path(geometry.__file__)),
                'Wrong preparation version')
        x = f['x']
    require(x.shape==(10, 64, 64, 64) and x.dtype==np.float32 and np.isfinite(x).all(),
            'Wrong model tensor')
    return x


def original(net, x, root, prior, position):
    explanation = net.explain(x)
    e.verify_original(net, x, explanation)
    if position is not None:
        require(prior['probabilities'][position]==explanation.probability and
                prior['logits'][position]==explanation.raw and
                prior['explanation'][position]['layer']==list(explanation.layer),
                'Stored validation estimate changed')
        path = root/'report/attribution'/f'E_{position:02}.npz'
        require(path.is_file() and not path.is_symlink(), 'No stored validation field')
        with np.load(path, allow_pickle=False) as saved:
            require(np.array_equal(explanation.signed, saved['signed']) and
                    np.array_equal(explanation.components, saved['components']),
                    'Stored validation map changed')
    return explanation


def hashed(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def fields(net, x, base):
    """Before physical interpolation. Live viewing also requires usable display geometry."""
    _, other = maps.compare(net, x, base)
    result = dict(original=base.signed, **other)
    require(tuple(result)==e.REFERENCES, 'Unknown reference')
    return result


def assess(net, x, base):
    before = hashed(x)
    signed = fields(net, x, base)
    mask = x[1] > np.finfo(np.float32).eps
    present = {k:v for k, v in signed.items() if replace(base, signed=v).display(mask) is not None}
    result = e.evaluate(net, x, base, present) if 'original' in present else {}
    for key in e.REFERENCES:
        if key not in result:
            result[key] = dict(unavailable='map')
    require(before==hashed(x), 'Original changed')
    return dict(input=before, probability=base.probability, raw=base.raw, target=base.called_ad,
                fields={k:hashed(a) for k, a in signed.items()}, views=result)


def estimate(values):
    s = attribution.summary(values, seed=BOOT, n=RESAMPLES)
    require(s['missing']==0, 'Nonfinite summary')
    return dict(mean=s['mean'], median=s['median'], ci=s['ci'])


def endpoints(view, key):
    row = view['effects'][key]
    v = row['drops']
    return dict(high=v[0], low=v[1], control=row['mean'], extra=row['extra'],
                absolute=row['absolute'], absolute_high=abs(v[0]),
                absolute_control=sum(map(abs, v[2:]))/4,
                lowest=min(v[2:]), highest=max(v[2:]), high_minus_low=v[0]-v[1])


def balance(view):
    return dict(blocks=len(view['sets'][0]), focus=view['fractions'][0],
                low=view['fractions'][1], control=sum(view['fractions'][2:])/4,
                mismatch=sum(view['tissue'][1:])/4, low_mismatch=view['tissue'][0],
                occupancy=sum(view['occupancy'][1:])/4, low_occupancy=view['occupancy'][0],
                signal=view['amounts'][0], anatomy=view['amounts'][1],
                high_signal=view['factors'][0][0], high_anatomy=view['factors'][0][1],
                residual=view['residual'][0], residual_control=sum(view['residual'][2:])/4,
                residual_extra=view['residual'][0]-sum(view['residual'][2:])/4)


def describe(items):
    require(len({tuple(x) for x in items})<=1, 'Endpoints vary across copies')
    return {k:estimate([item[k] for item in items]) for k in items[0]} if items else {}


def aggregate(rows):
    counts = Counter(v['unavailable'] for v in rows if 'unavailable' in v)
    usable = [v for v in rows if 'unavailable' not in v]
    require(len(rows)==sum(counts.values())+len(usable) and
            set(counts)<={'map','support','amount'}, 'Unknown unavailability')
    changes = {}
    for key in e.CONDITIONS:
        items = [endpoints(r,key) for r in usable]
        comparisons = [v['extra'] for v in items]
        changes[key] = dict(larger=sum(v>0 for v in comparisons),
                            same=sum(v==0 for v in comparisons),
                            rise=sum(v['high']<0 for v in items),
                            decline=sum(v['high']>0 for v in items), estimates=describe(items))
    return dict(attempts=len(rows), available=len(usable), missing=dict(counts),
                edits=len(usable)*18, balance=describe([balance(v) for v in usable]),
                changes=changes)


def summarize(records):
    groups = {}
    for split in SPLITS:
        items = [r['views'] for r in records if r['split']==split]
        require(len(items)==dict(train=32, val=11)[split], 'Missing input')
        groups[split] = {k:aggregate([r[k] for r in items]) for k in e.REFERENCES}
    require(len(records)==43, 'Unexpected input')
    return groups


def checksum(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run(root):
    where = root/FOLDER
    private(where)
    method, rows, net, prior = setup(root)
    receipt = where/'method.json'
    if receipt.exists():
        require(read(receipt)==method and not receipt.is_symlink(), 'Wrong experiment version')
    else:
        require(not any(where.iterdir()), 'Unexpected earlier records')
        write_json(receipt, method)
    results, sources = [], {}
    pos = 0
    for i, row in enumerate(rows):
        split = row['split']
        j = pos if split=='val' else None
        pos += int(j is not None)
        key = dict(index=i, split=split, tensor=row['tensor'], method=checksum(method))
        path = where/f'{i:02}.json'
        require(not path.is_symlink(), 'Untrusted receipt')
        x = tensor(root, i, row)
        base = original(net, x, root, prior, j)
        if not path.exists():
            record = dict(split=split, **assess(net, x, base))
            write_json(path, dict(key=key, data=record, digest=checksum(record)))
        item = read(path)
        record = item['data']
        require(item['key']==key and item['digest']==checksum(record) and
                record['input']==hashed(x) and record['probability']==base.probability and
                record['fields']['original']==hashed(base.signed) and record['split']==split,
                'Experiment identity failure')
        results.append(record)
        sources[path.name] = digest(path)
        print('WHV-E3 · measured', i+1, 'of', len(rows), flush=True)
    require(pos==11 and signature(root)==method, 'Source modified')
    groups = summarize(results)
    write_json(where/'summary.json', dict(method=method, sources=sources, groups=groups))
    print('WHV-E3 · completed 43 inputs and',
          sum(v['edits'] for g in groups.values() for v in g.values()), 'controlled edits.')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    run(cli.parse_args().root)
