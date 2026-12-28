"""WHV-S1. Local sensitivity to normalized T1 at native source frames."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from cortex import sensitivity
from cortex.geometry import Projector
from cortex.inference import Ensemble
from cortex.study.cache import private, write_json
from cortex.study.fit import manifest, load_array
from cortex.study.freeze import verify_lock
from cortex.study.prepare import digest, require

ARMS = 'ABCDE'


def median(x):
    return float(np.median(x)) if x else None


def aggregate(items):
    n = len(items)
    valid = [q for q in items if q['ok']]
    nonzero = [q for q in valid if q['active']]
    return dict(n=n, failed=n-len(valid), zero=len(valid)-len(nonzero),
                planes=sum(r['acquired'] for r in items),
                tissue_planes=sum(r['brain'] for r in items),
                evaluable_planes=sum(r['brain'] for r in valid),
                active_planes=sum(r['active'] for r in valid),
                all_active_scans=sum(r['active'] == r['brain'] for r in valid),
                median_fraction=median([r['active']/r['brain'] for r in valid]),
                median_norm=median([r['total'] for r in valid]),
                median_frames_for_90=median([r['frames_for_90'] for r in nonzero]),
                median_fraction_for_90=median([r['frames_for_90']/r['brain'] for r in nonzero]),
                max_abs_error=max((r['error'] for r in valid), default=None))


def evaluate(root, out):
    private(out)
    torch.set_num_threads(2)
    run = root/'run'
    tensors = root/'tensors'
    lock = verify_lock(tensors, run)
    frozen = digest(run/'lock.json')
    validation = json.loads((root/'report/validation.json').read_text())
    require(frozen == validation['lock'] and lock['candidate'] == 'E',
            'Study requires the original E lock')
    nets = {k: Ensemble.load(run/'frozen'/(k+'.pt'),lock['arms'][k]['sha256']) for k in ARMS}
    records = {}
    rows = manifest(tensors)
    for role in ('val','train'):
        selected = [(i,r) for i,r in enumerate(rows) if r['split'] == role]
        results = {k: [] for k in ARMS}
        for j, (i, row) in enumerate(selected):
            src = root/'development'/f'case_{i:03}.npz'
            with load_array(tensors,i,row) as f:
                require(digest(src) == str(f['source']), 'Native image mismatch')
                x, grid = f['x'], f['grid']
            with np.load(src,allow_pickle=False) as f:
                labels = f['labels']
            projector = Projector(labels.shape, np.eye(4), grid)
            coverage = projector.support(labels > 0)
            require(coverage == row['coverage'], 'Coverage changed')
            case = SimpleNamespace(features=x, projector=projector, coverage=coverage)
            for arm,net in nets.items():
                value = net.predict(x if arm == 'E' else x[:1])[0].item()
                if role == 'val':
                    require(abs(value-validation['models'][arm]['probabilities'][j]) <= 1e-6,
                            'Validation check failed')
                try:
                    z = sensitivity.source_profile(net,case,labels,value)
                    result = {k:v for k,v in z.items() if k not in ('pixels','shares')}
                    result['ok'] = True
                except ValueError as err:
                    result = dict(ok=False, brain=coverage['brain'], acquired=len(labels),
                                  failure=str(err))
                results[arm].append(result)
            print(f'Native frame sensitivity · {role} {j+1}/{len(selected)}',flush=True)
        records[role] = results
    summary = {k:{arm:aggregate(v) for arm,v in section.items()} for k,section in records.items()}
    write_json(out/'source_planes.json', dict(lock=frozen, method=digest(Path(__file__)),
               derivative=digest(Path(sensitivity.__file__)), records=records, summary=summary))
    print('WHV-S1 finished', flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    opts=parser.parse_args()
    evaluate(opts.root,opts.out)
