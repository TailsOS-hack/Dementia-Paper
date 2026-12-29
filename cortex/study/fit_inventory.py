"""Read-only independent count of paired development files and epoch histories.

This supplements the original reproduction and training checks. It never reads
or deserializes a checkpoint as a model, and returns only aggregate counts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
from pathlib import Path


STUDIES = dict(run='ABCDEN', p2='ABCDENF', i1='IJ', g1='GH')
EXPECTED = dict(run=90, p2=141, i1=66, g1=66)
SEEDS = (101, 307, 809)


def check(condition):
    if not condition:
        raise ValueError('Core retraining inventory mismatch')


def schedule(study, model):
    check(study in STUDIES and model in STUDIES[study] and len(model)==1)
    plan = {}
    if study!='run':
        for a,b in combinations(range(4),2):
            plan[f'omit{a}{b}'] = (10+4*a+b, [a,b])
    if study=='run' or model in 'FGHIJ':
        prefix = 'fold' if study=='run' else 'omit'
        for k in range(4):
            plan[prefix+str(k)] = (k,[k])
        plan['refit'] = (-1,[])
    return {f'{name}_{seed}':(seed,code,omit) for name,(code,omit) in plan.items()
            for seed in SEEDS}


def read(path):
    check(path.is_file() and not path.is_symlink())
    return path.read_bytes()


def digest(data):
    return sha256(data).hexdigest()


def lock(path):
    raw = read(path/'lock.json')
    check(digest(raw)==read(path/'lock.sha256').decode('ascii').strip())
    return json.loads(raw)


def verify(r, arm, task, folds):
    seed,tag,omit = task
    check((r['arm'],r['seed'],r['fold'])==(arm,seed,tag))
    check(isfinite(r['seconds']) and r['seconds']>0 and r['parameters']>0)
    check(len(folds)==32 and Counter(folds)==Counter({i:8 for i in range(4)}))
    outside = [i for i,k in enumerate(folds) if k in omit]
    inside = [i for i,k in enumerate(folds) if k not in omit]
    check(outside==r['excluded_ids'] and inside==r['training_ids'])
    check(len(r['train_logits'])==len(inside) and len(r['excluded_logits'])==len(outside))
    check(all(map(isfinite, r['train_logits']+r['excluded_logits'])))
    check([v['epoch'] for v in r['history']]==list(range(1,37)))
    for epoch in r['history']:
        check(all(map(isfinite,epoch.values())) and epoch['weighted_loss']>=0
              and 0<=epoch['augmented_accuracy']<=1)
    # Comparing a serialization preserves negative zero and integer vs float.
    return json.dumps({k:v for k,v in r.items() if k!='seconds'},sort_keys=True,allow_nan=False)


def compare(paths, seen):
    a,b = paths
    for p in (a,b):
        stat = p.stat()
        inode = (stat.st_dev,stat.st_ino)
        check(inode not in seen)
        seen.add(inode)
    x,y = read(a),read(b)
    check(len(x)>0 and x==y)
    return digest(x)


def inspect(first, early, later):
    baseline = [lock(base/'run') for base in (first,early)]
    folds = baseline[0]['folds']
    check(folds==baseline[1]['folds'])
    seen = set()
    counts = {}
    for study,arms in STUDIES.items():
        bases = [first/study,(early if study=='run' else later)/study]
        locks = baseline if study=='run' else list(map(lock,bases))
        total = Counter()
        for arm in arms:
            tasks = schedule(study,arm)
            dirs = [base/arm for base in bases]
            for d in dirs:
                check({f.stem for f in d.glob('*.pt')}==set(tasks))
                check({f.stem for f in d.glob('*.json') if f.name!='method.json'}==set(tasks))
            for name,task in tasks.items():
                weights = compare([d/(name+'.pt') for d in dirs],seen)
                normalized = []
                for d,manifest in zip(dirs,locks,strict=True):
                    raw = read(d/(name+'.json'))
                    r = json.loads(raw)
                    check(r['model_hash']==weights)
                    if study=='run':
                        check(manifest['arms'][arm]['records'][name]==digest(raw))
                    else:
                        v = manifest['fits'][arm][name]
                        check(v['weights']==weights and v['record']==digest(raw))
                        check(r['omitted']==task[2])
                    normalized.append(verify(r,arm,task,folds))
                check(normalized[0]==normalized[1])
                total['fits'] += 1
                total['epochs'] += len(r['history'])
                total['in_training'] += len(r['training_ids'])
                total['omitted'] += len(r['excluded_ids'])
                total['cpu' if r['device']=='cpu' else 'mps'] += 1
                check(r['device']==('mps' if arm in 'ABCN' else 'cpu'))
        check(total['fits']==EXPECTED[study])
        counts[study] = total
    combined = sum(counts.values(),Counter())
    check((len(seen),combined['fits'],combined['epochs'])==(726,363,13068))
    check(combined['in_training']+combined['omitted']==32*363)
    return dict(studies=counts,total=combined)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('original','p1_replica','later_replica'):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    print(json.dumps(inspect(args.original,args.p1_replica,args.later_replica),indent=2))
