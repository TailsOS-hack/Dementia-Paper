"""Compare two protected WHV-P1 evaluations without releasing individual results.

The inference replay uses the original lock. A full retraining also checks the
inputs, checkpoints and calibration. Never choose between the two runs here.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import numpy as np

from cortex.networks import ARMS, SEEDS
from cortex.study.cache import private, write_json
from cortex.study.freeze import CONTROLS, verify_lock
from cortex.study.prepare import digest, require


def read(path):
    return json.loads(path.read_text())


def max_error(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    require(a.shape == b.shape and a.size > 0 and np.isfinite(a).all() and
            np.isfinite(b).all(), 'Mismatched or nonfinite arrays')
    return float(np.max(np.abs(a - b)))


def reports(root, case, lock):
    data = read(case/'validation.json')
    require(data['lock'] == digest(root/'run/lock.json') and
            data['candidate'] == lock['candidate'], 'Evaluation does not match the sealed model')
    require(set(data['models']) == set(ARMS) | set(CONTROLS), 'Missing model or control')
    for key, model in data['models'].items():
        obj = lock['arms' if key in ARMS else 'controls'][key]
        require(len(model['probabilities']) == 11 and model['results']['n'] == 11 and
                obj['calibration']['threshold'] == model['results']['threshold'],
                'Validation cohort or threshold changed')
        if key in ARMS:
            require(len(model['explanation']) == 11, 'Missing explanation check')
            for item in model['explanation']:
                item.pop('seconds')
    del data['lock']
    return data


def call_differences(a, b):
    p, q = a['probabilities'], b['probabilities']
    err = max_error(p, q)
    x, y = [d['results']['threshold'] for d in (a, b)]
    require(0 <= x <= 1 and 0 <= y <= 1, 'Invalid threshold')
    return dict(score_max_difference=err, threshold_difference=abs(x-y),
                changed_calls=int(np.sum((np.array(p) >= x) != (np.array(q) >= y))))


def map_differences(a, b, keys):
    require(all({p.name for p in root.glob('*.npz')} == keys for root in (a, b)),
            'Missing or unexpected attribution file')
    identical = 0
    largest = 0.
    for key in sorted(keys):
        x, y = a/key, b/key
        identical += digest(x) == digest(y)
        with np.load(x, allow_pickle=False) as f, np.load(y, allow_pickle=False) as g:
            require(set(f.files) == set(g.files) == {'signed', 'components'},
                    'Invalid attribution arrays')
            for field in ('signed', 'components'):
                largest = max(largest, max_error(f[field], g[field]))
    return dict(count=len(keys), identical_files=identical, max_difference=largest)


def fit_checks(folder, lock):
    hashes = {}
    for key in ARMS:
        records = lock['arms'][key]['records']
        expect = {f'{part}_{seed}' for part in ('refit', 'fold0', 'fold1', 'fold2', 'fold3')
                  for seed in SEEDS}
        require(set(records) == expect, 'Invalid training manifest')
        for name, sha in records.items():
            record = folder/'run'/key/(name+'.json')
            checkpoint = folder/'run'/key/(name+'.pt')
            require(digest(record) == sha and digest(checkpoint) == read(record)['model_hash'],
                    'Fit record or checkpoint modified')
            hashes[(key, name)] = digest(checkpoint)
    return hashes


def inputs(folder):
    records = read(folder/'development/index.json')
    tensors = read(folder/'tensors/index.json')['participants']
    require(len(records) == len(tensors) == 43, 'Missing study inputs')
    for i, (r, t) in enumerate(zip(records, tensors)):
        name = f'case_{i:03}.npz'
        require(digest(folder/'development'/name) == r['cache'] and
                digest(folder/'tensors'/name) == t['tensor'] and all(t[k] == r[k] for k in r),
                'Input reassembly failed')
    return records, tensors


def compare(original, other, destination, replay=False):
    private(destination)
    require(original.resolve() != other.resolve(), 'Use a separate run or replay')
    root = original if replay else other
    reference = original/'report'
    second = other if replay else other/'report'
    require(reference.resolve() != second.resolve(), 'Cannot compare a report to itself')
    a = verify_lock(original/'tensors', original/'run')
    b = a if replay else verify_lock(root/'tensors', root/'run')
    left, right = reports(original, reference, a), reports(root, second, b)
    differences = {key: call_differences(left['models'][key], right['models'][key])
                   for key in left['models']}
    keys = {f'{arm}_{i:02}.npz' for arm in ARMS for i in range(11)}
    maps = map_differences(reference/'attribution', second/'attribution', keys)
    result = dict(mode='replay' if replay else 'retraining',
                  same_candidate=a['candidate'] == b['candidate'],
                  validation_equal_excluding_timing_and_lock=left == right,
                  differences=differences, attributions=maps)
    if not replay:
        orig, copy = inputs(original), inputs(other)
        require(all(all(x[k] == y[k] for k in ('split','sha256','pixel','age','code','y'))
                    for x, y in zip(orig[0],copy[0])), 'Different participant keys or order')
        require(a['folds'] == b['folds'], 'Repeated run used different folds')
        fits_a, fits_b = fit_checks(original, a), fit_checks(other, b)
        result.update(same_prepared_inputs=orig[0] == copy[0], same_tensor_index=orig[1] == copy[1],
                      same_method=a['method'] == b['method'], same_controls=a['controls'] == b['controls'],
                      checkpoints=len(fits_a),
                      identical_checkpoints=sum(fits_a[k] == fits_b[k] for k in fits_a),
                      identical_ensembles=sum(a['arms'][k]['sha256'] == b['arms'][k]['sha256'] for k in ARMS),
                      same_calibrations=all(a['arms'][k]['calibration'] == b['arms'][k]['calibration'] for k in ARMS),
                      max_oof_probability_difference=max(max_error(a['arms'][k]['oof'],
                                                                  b['arms'][k]['oof']) for k in ARMS),
                      max_oof_logit_difference=max(max_error(a['arms'][k]['oof_logits'],
                                                            b['arms'][k]['oof_logits']) for k in ARMS))
    write_json(destination/(result['mode']+'.json'), result)
    print('Identical validation results excluding lock and runtime:',
          result['validation_equal_excluding_timing_and_lock'])
    print('Largest absolute score difference:', max(v['score_max_difference'] for v in differences.values()))
    print('Calls changed:', sum(v['changed_calls'] for v in differences.values()))
    print('Attribution comparison:', maps)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('original','other','destination'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--replay', action='store_true', help='Other directory is the fresh inference report')
    opts = parser.parse_args()
    compare(opts.original, opts.other, opts.destination, opts.replay)
