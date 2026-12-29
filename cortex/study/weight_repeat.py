"""Compare two full P5 training runs without publishing participant identifiers."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from cortex.study import repeat_training as repeat, slice_weight as sw
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def normalize(lock, root, parent):
    """Match timing-dependent parent hashes only after independent P2 verification."""
    obj = deepcopy(lock)
    previous = obj['method']['inputs']['nested']
    require(previous == digest(root/'p2/lock.json') and parent, 'Missing paired parent')
    obj['method']['inputs']['nested'] = parent
    require(set(obj['fits']) == set(sw.ARMS), 'Missing training arm')
    expected = {sw.base.name(p, s) for p in sw.SPLITS for s in sw.networks.SEEDS}
    for arm, fits in obj['fits'].items():
        require(set(fits) == expected, 'Unexpected or incomplete fit set')
        for key, proof in fits.items():
            record = root/'slice-weighting'/arm/(key+'.json')
            require(digest(record) == proof['record'] and digest(record.with_suffix('.pt')) ==
                    proof['weights'] == read(record)['model_hash'], 'Changed P5 artifact')
            proof['record'] = repeat.normalized_record(read(record))
    return obj


def compare(first, second, out):
    require(first.resolve() != second.resolve(), 'Use two different training roots')
    normalized = []
    selections = []
    for root in (first, second):
        base = repeat.check(root, 'p2', None)
        lock = sw.check_receipt(root)
        normalized.append(normalize(lock, root, base['normalized']))
        selections.append(digest(root/'slice-weighting/lock.json'))
    require(repeat.canonical(normalized[0]) == repeat.canonical(normalized[1]),
            'P5 training differences detected')
    private(out.parent)
    summary = dict(method=sw.VERSION, selections=selections, training=repeat.canonical(normalized[0]),
                   checkpoints=sum(len(v) for v in normalized[0]['fits'].values()),
                   models=repeat.canonical(normalized[0]['models']))
    write_json(out, summary)
    print('Matched 66 P5 fits, all weights, histories and calibrations.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('first', 'second', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.first, args.second, args.out)
