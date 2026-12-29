"""WHV-R2. Compare standard vs motion with one observation per person per contrast."""
from __future__ import annotations
from collections import Counter,defaultdict
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from cortex.study import attribution as xi, harmony_evaluate as register, motion_score as run
from cortex.study import quality_holdout
from cortex.study.cache import private, write_json
from cortex.study.motion_fetch import CONDITIONS
from cortex.study.overlap import read
from cortex.study.prepare import require, digest


def counts(rows,t):
    ok = [r for r in rows if r['scored']]
    return dict(total=len(rows),accepted=sum(r['accepted'] for r in rows),
                scored=len(ok),explained=sum(r['explained'] for r in rows),
                positive=sum(bool(r.get('positive')) for r in rows),
                decile=sum(bool(r.get('decile')) for r in rows),above=sum(r['p']>=t for r in ok),
                score=xi.summary([r['p'] for r in ok]) if len({r['participant'] for r in rows})==len(rows)
                      else None,
                failures=dict(Counter(r['failure'] for r in rows if 'failure' in r)))


def field(directory,row):
    file = directory/f"{row['i']:03}.npz"
    require(digest(file)==row['archive'],'Attribution archive changed')
    with np.load(file,allow_pickle=False) as data:
        return dict(signal=data['signal'],occ=data['occ'],signed=data['signed'],step=float(data['step']))


def pair(first,second,threshold,lookup):
    item = dict(acquired=second is not None,first=first['scored'],
                second=second is not None and second['scored'],paired=False,
                registered=False,attempted=False,rank=None,dice=None)
    if not item['acquired']:
        return item
    if not (item['first'] and item['second']):
        return item
    p,q = first['p'],second['p']
    changed = (q>=threshold)!=(p>=threshold)
    item.update(paired=True,signed=q-p,absolute=abs(q-p),flip=changed,
                up=p<threshold<=q,down=q<threshold<=p)
    if not (first['explained'] and second['explained']):
        return item
    fixed,moving = lookup(first),lookup(second)
    item['attempted'] = True
    try:
        result = register.align(fixed,moving)
    except (RuntimeError,ValueError):
        item['failure'] = 'registration'
        return item
    item['mask'] = result['mask_dice']
    if not result['usable']:
        item['failure'] = result['reason']
        return item
    item['registered'] = True
    item.update(xi.agreement(fixed['signed'],result['signed'],(fixed['occ']>.1)&result['mask']))
    return item


def paired_summary(values):
    n = len(values)
    observed = [r for r in values if r['acquired']]
    paired = [r for r in observed if r['paired']]
    result = dict(total=n,acquired=len(observed),missing=n-len(observed),scored=len(paired),
                  standard_only=sum(r['first'] and not r['second'] for r in observed),
                  motion_only=sum(r['second'] and not r['first'] for r in observed),
                  neither=sum(not r['second'] and not r['first'] for r in observed),
                  flips=sum(r['flip'] for r in paired),up=sum(r['up'] for r in paired),
                  down=sum(r['down'] for r in paired),
                  registration_attempts=sum(r['attempted'] for r in paired),
                  registered=sum(r['registered'] for r in paired),
                  map_failures=dict(Counter(r['failure'] for r in paired if 'failure' in r)))
    result['retention'] = xi.summary([r['second'] for r in observed if r['first']])
    result['coverage_change'] = xi.summary([int(r['second'])-int(r['first']) for r in observed])
    for field in ('signed','absolute','flip','rank','dice','mask'):
        result[field] = xi.summary([r.get(field) for r in values])
    return result


def summarize(rows,t,lookup,progress=False):
    by = defaultdict(dict)
    for row in rows:
        key = row['condition']
        table = by[row['participant']]
        require(key in CONDITIONS and key not in table,'Unrecognized or duplicate acquisition')
        table[key] = row
    result = dict(total=len(rows),n=len(by),threshold=t,
                  conditions={k:counts([r for r in rows if r['condition']==k],t) for k in CONDITIONS},
                  grades={str(g):counts([r for r in rows if r['grade']==g],t) for g in (1,2,3)},
                  parity=max((r['parity'] for r in rows if r['explained']),default=None),
                  failures=dict(Counter(r['failure'] for r in rows if 'failure' in r)))
    subjects = []
    for i,(person,group) in enumerate(sorted(by.items()),1):
        require('standard' in group,'Missing reference')
        rec = {'participant':person}
        for k in CONDITIONS[1:]:
            rec[k] = pair(group['standard'],group.get(k),t,lookup)
        subjects.append(rec)
        if progress and i%10==0:
            print(f'Paired motion · {i}/{len(by)} people',flush=True)
    for k in CONDITIONS[1:]:
        result[k] = paired_summary([r[k] for r in subjects])
    both = [r for r in subjects if all(r[k]['acquired'] for k in CONDITIONS[1:])]
    full = [r for r in both if all(r[k]['paired'] for k in CONDITIONS[1:])]
    result['triplets'] = dict(acquired=len(both),paired=len(full),difference=xi.summary(
        [r['headmotion2']['absolute']-r['headmotion1']['absolute'] for r in full]))
    return result,subjects


def report(root,folder,out):
    private(out)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    index = read(folder/'index.json')
    require(index['method']==run.signature(root),'Inputs changed')
    rows = index['rows']
    for r,q in zip(rows,quality_holdout.audit(root),strict=True):
        require(r['digest']==q['digest'],'Acquisition mismatch')
        r.update({k:q[k] for k in ('participant','condition','grade')})
    summary,paired = summarize(rows,index['threshold'],lambda r:field(folder,r),True)
    require(summary['total']==436 and summary['n']==148 and summary['triplets']['acquired']==140,
            'Incorrect sample or missingness')
    method = dict(code=digest(Path(__file__)),input=digest(folder/'index.json'),
                  registration=digest(Path(register.__file__)),sitk=sitk.Version_VersionString())
    write_json(out/'pairs.json',paired)
    write_json(out/'summary.json',dict(version='WHV-R2',method=method,summary=summary))
    print('Paired study complete. No clinical outcomes evaluated.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('root','scores','out'):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    report(args.root,args.scores,args.out)
