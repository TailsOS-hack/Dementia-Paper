"""L12 receipt recheck from original arrays, paired outcomes and sparse label counts.

No classifier or repeat segmentation. Post-segmentation edge areas were counted
twice before the in-memory estimated labels were released. Here, recheck the
decision rules from those counts and compare with the stored study estimates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cortex import anatomy
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import require, digest

NAMES = ('inferior','superior','posterior','anterior','left','right')
ARMS = ('short','padded')
ALLOWED = ('prepared','margin','size','structures','contrast','blank','geometry',
           'extent','empty','intensity')


def check_tree(expected, seen):
    """Check the complete field set, accepting roundoff only for real values."""
    if isinstance(expected,dict):
        require(isinstance(seen,dict) and expected.keys()==seen.keys(), 'Different report fields')
        return sum(check_tree(v,seen[k]) for k,v in expected.items())
    if isinstance(expected,list):
        require(isinstance(seen,list) and len(expected)==len(seen), 'Inconsistent vector')
        return sum(check_tree(a,b) for a,b in zip(expected,seen,strict=True))
    if isinstance(expected,float):
        require(type(seen) in (int,float) and math.isfinite(seen) and
                abs(expected-seen)<=1.e-12*max(abs(expected),1.),'Different measured value')
    else:
        require(type(expected) is type(seen) and seen==expected, 'Different count or designation')
    return 1


def code(obj):
    return hashlib.sha256(json.dumps(obj,allow_nan=False,sort_keys=True).encode('utf-8')).hexdigest()


def pixels(array):
    return hashlib.sha256(array.tobytes(order='C')).hexdigest()


def mask_table(cells, old):
    """Recover all retained label totals and compare the reference marginal by class."""
    counts = np.zeros((256,256),dtype='int64')
    for t,value in cells.items():
        i,j = divmod(int(t),256)
        require(str(i*256+j)==t and i in anatomy.LABELS and j in anatomy.LABELS and
                type(value) is int and 0<value<=old.size,'Unrecognized joint count')
        counts[i,j] = value
    original = np.bincount(old.reshape(-1),minlength=256)
    require(np.array_equal(counts.sum(axis=1),original),'Original marginal mismatch')
    a = old.size-int(counts[0].sum())
    b = old.size-int(counts[:,0].sum())
    both = int(counts[1:,1:].sum())
    correct = int(np.diagonal(counts[1:,1:]).sum())
    require(a>0,'Missing old tissue')
    return dict(kept=a,estimated=b,overlap=both,identical=correct,
                dice=2*both/(a+b),agreement=correct/(old.size-int(counts[0,0])),volume_change=b/a-1)


def boundaries(array):
    return [int((np.moveaxis(array,i,0)[k]!=0).sum()) for i in range(3) for k in (0,-1)]


def confirm_border(raw, m):
    """Use input variability only, with no information about the removed planes."""
    require(len(m['border'])==len(m['current'])==6,'Missing edge')
    maximum = []
    for axis in range(3):
        lines = np.moveaxis(raw,axis,0)
        for order in (0,1):
            j = axis*2+order
            edge = m['border'][j]
            window = lines if order==0 else lines[::-1]
            start = next((i for i,v in enumerate(window) if np.ptp(v)>0),None)
            if start is None:
                require(edge is None,'No variable plane')
                continue
            pos = start if order==0 else len(window)-start-1
            require(edge is not None and edge['first']==pos and
                    len(edge['areas'])==len(window[start:start+3]),'Different border location')
            require(all(type(v) is int and 0<=v<=window[0].size for v in
                        [m['current'][j],*edge['areas']]),'Outside area range')
            if start==0:
                require(edge['areas'][0]==m['current'][j], 'Incompatible contacts')
            maximum.extend(edge['areas'])
    if None in m['border']:
        return None
    return max(maximum)


def prepare(raw, labels, person, side=None, padded=False):
    """Recreate the saved geometry and reference tissue independently of the runner."""
    if side is None:
        return raw,labels,np.s_[:,:,:],dict(mode='clean')
    k, high = divmod(side,2)
    require(high==(k+person)%2, 'Unbalanced direction allocation')
    count = int(np.count_nonzero(labels))
    profile = np.asarray([(v>0).sum() for v in np.moveaxis(labels,k,0)])
    accumulation = np.add.accumulate(profile[::-1] if high else profile)
    chosen = int(np.flatnonzero(100*accumulation>=count).min())+1
    lo, hi = (0,len(profile)-chosen) if high else (chosen,len(profile))
    selection = [slice(None)]*3
    selection[k] = slice(lo,hi)
    keep = tuple(selection)
    before = 0 if chosen==1 else int(accumulation[chosen-2])
    remain = int(np.count_nonzero(labels[keep]))
    require(100*before<count<=100*(count-remain) and remain>0,'Incorrect minimal loss')
    plan = dict(original=count,depth=chosen,prior=before,removed=count-remain,face=NAMES[side],
                high=bool(high),axis=k,mode=ARMS[padded])
    if not padded:
        return raw[keep],labels[keep],np.s_[:,:,:],plan
    x,y = raw.copy(),labels.copy()
    idx = [slice(None)]*3
    idx[k] = slice(hi,None) if high else slice(lo)
    x[tuple(idx)],y[tuple(idx)] = 0,0
    return x,y,keep,plan


def challenge(entry, raw, labels, case, side, padded=False):
    x,y,kept,details = prepare(raw,labels,case,side,padded)
    check_tree(details,entry['geometry'])
    require(list(x.shape)==entry['shape'] and pixels(x)==entry['input'] and
            pixels(x[kept])==entry['retained'], 'Changed input or retained values')
    fixed = boundaries(y)
    proof = entry['proof']
    require(proof['fixed']==fixed and proof['fixed_warning'] is (max(fixed)>179),
            'Reference contact discrepancy')
    result = entry['output']
    status = result['outcome']
    m = result['metrics']
    require(status in ALLOWED,'Unexpected stopping condition')
    row = dict(id=case,side=side,mode=details['mode'],status=status,fixed=max(fixed)>=180)
    if side is not None:
        row.update(depth=details['depth'],loss=details['removed']/details['original'],
                   cut_reference=fixed[side])
    if m is None:
        require(status not in ('margin','prepared') and side is not None and
                set(proof)=={'fixed','fixed_warning'},'Unexpected missing label comparison')
        return row
    require(proof['inspected']==y[kept].size,'Changed comparison area')
    metrics = mask_table(proof['histogram'],y[kept])
    check_tree(metrics,{k:m[k] for k in metrics})
    outer = max(m['current'])
    first_three = confirm_border(x,m)
    require(m['alert'] is (outer>179) and
            m['candidate'] is (None if first_three is None else first_three>179),
            'Altered contact criteria')
    if status in ('prepared','margin'):
        require((outer>=180)==(status=='margin'),'Contradictory margin outcome')
    if side is None:
        require(status=='prepared' and metrics['agreement']==1 and
                m['at_cut'] is None and m['current']==fixed,'Incorrect replay on clean input')
    else:
        require(type(m['at_cut']) is int and 0<=m['at_cut']<=x.size//x.shape[side//2],
                'Invalid cut area')
        if not padded:
            require(m['at_cut']==m['current'][side],'Inconsistent area at cut')
        else:
            require(m['current'][side]<=m['padding'],'Padded contact exceeds padded labels')
    require(type(m['padding']) is int and 0<=m['padding']<=y.size-y[kept].size,
            'Invalid padding measurement')
    row.update(dice=metrics['dice'],agreement=metrics['agreement'],volume_change=metrics['volume_change'],
               padding=m['padding'],at_cut=m['at_cut'],outer=outer,variable=first_three)
    return row


def check_group(rows):
    fields = ('depth','loss','dice','agreement','volume_change','padding','at_cut',
              'cut_reference','outer','variable')
    d = {k:{} for k in fields}
    for field in fields:
        x = np.array([r[field] for r in rows if r.get(field) is not None],float)
        d[field]['n'] = len(x)
        if len(x):
            d[field].update(mean=float(x.mean()),median=float(np.quantile(x,.5)),
                            minimum=float(x.min()), maximum=float(x.max()))
    status = [r['status'] for r in rows]
    accepted = [r for r in rows if r['status']=='prepared']
    variable = [r for r in rows if r.get('variable') is not None]
    eligible = [r for r in accepted if r.get('variable') is not None]
    return dict(n=len(rows),people=len(set(r['id'] for r in rows)),
                outcome={k:status.count(k) for k in set(status)},prepared=len(accepted),
                any_prepared=len(set(r['id'] for r in accepted)),
                any_stopped=len(set(r['id'] for r in rows if r['status']!='prepared')),
                fixed=len([1 for r in rows if r['fixed']]),masks=d['dice']['n'],
                outer_alert=len([1 for r in rows if r.get('outer',0)>=180]),
                newly_occupied=len([1 for r in rows if r.get('padding',0)>0]),
                checked=len(variable),candidate=sum(r['variable']>=180 for r in variable),
                checked_prepared=len(eligible),flagged_prepared=sum(r['variable']>=180 for r in eligible),
                measures=d)


def recheck(rows):
    pairs = {}
    clean = {}
    for r in rows:
        i,j = r['id'],r['side']
        if j is None:
            require(r['mode']=='clean' and i not in clean and r['status']=='prepared',
                    'Unexpected clean count')
            clean[i] = r
        else:
            require(j in range(6) and j%2==(i+j//2)%2,'Different side')
            pair = pairs.setdefault((i,j),{})
            require(r['mode'] in ARMS and r['mode'] not in pair,'Unexpected pair')
            pair[r['mode']] = r
    require(sorted(clean)==list(range(32)) and len(pairs)==96 and
            {i for i,_ in pairs}==set(clean) and all(set(d)==set(ARMS) for d in pairs.values()),
            'Expected all clean and paired preparations')
    groups = {}
    deltas = [0]*32
    for side in [None,*range(6)]:
        table = {'both':0,'neither':0,'short_only':0,'padded_only':0}
        active = []
        for (i,j),pair in pairs.items():
            if side is not None and j!=side:
                continue
            active.append(pair)
            a = pair['short']['status']=='prepared'
            b = pair['padded']['status']=='prepared'
            if a==b:
                table['both' if a else 'neither'] += 1
            else:
                table['short_only' if a else 'padded_only'] += 1
            if side is None:
                deltas[i] += b-a
        require(sum(table.values())==(96 if side is None else 16),'Bad side count')
        groups['all' if side is None else NAMES[side]] = {
            'pairs':table, **{k:check_group([v[k] for v in active]) for k in ARMS}}
    gen = np.random.Generator(np.random.PCG64(120096))
    # Independent draw batches and interpolation on integer sums.
    draws = []
    for _ in range(100):
        selections = gen.choice(np.arange(32),size=(100,32))
        draws.extend(sum(deltas[j] for j in r) for r in selections)
    draws.sort()
    ends = []
    for p in (.025,.975):
        z = p*(len(draws)-1)
        k = math.floor(z)
        ends.append((draws[k]+(z-k)*(draws[k+1]-draws[k]))/96)
    effect = dict(n=32,positive=sum(v>0 for v in deltas),negative=sum(v<0 for v in deltas),
                  tied=deltas.count(0),difference=math.fsum(deltas)/96,ci=ends)
    return dict(clean=check_group(list(clean.values())),groups=groups,effect=effect)


def verify(root):
    folder = root/'coverage-replay'
    private(folder)
    complete = read(folder/'complete.json')
    method = read(folder/'method.json')
    output = read(folder/'summary.json')
    here = Path(__file__).resolve()
    base = here.parents[2]
    plan = digest(base/'docs/whole-volume/coverage-replay.md')
    control = dict(study='WHV-L12',source=digest(folder/'complete.json'),plan=plan,
                   analysis=digest(here.with_name('coverage_summary.py')),draws=10000,seed=120096)
    require(output['method']==control and method['plan']==plan and method['study']=='WHV-L12' and
            method['locked']==digest(root/'run/lock.json')==(root/'selection.sha256').read_text().strip()
            and method['roster']==digest(root/'tensors/index.json') and
            method['runner']==digest(here.with_name('coverage_experiment.py')) and
            complete['method']==digest(folder/'method.json') and len(complete['files'])==224,
            'Source or specification changed')
    module_names = ('anatomy','geometry','scan','study.prepare','study.fit','study.freeze',
                    'study.coverage_replay','study.coverage_control')
    hashes = {'cortex.'+k:digest(base/'cortex'/(k.replace('.','/')+'.py')) for k in module_names}
    require(hashes==method['modules'] and method['atlas']==anatomy.MODEL_DIGEST,'Changed source files')
    people = read(root/'tensors/index.json')['participants']
    by_code = {p['pixel']:i for i,p in enumerate(people) if p['split']=='train'}
    require(len(by_code)==sum(p['split']=='train' for p in people)==32,'Wrong training set')
    checks = []
    for rank,key in enumerate(sorted(by_code)):
        i = by_code[key]
        person = people[i]
        path = root/'development'/f'case_{i:03}.npz'
        require(not path.is_symlink() and digest(path)==person['cache'],'Different input cache')
        with np.load(path,allow_pickle=False) as originals:
            raw, labels = originals['volume'],originals['labels']
            require(str(originals['atlas'])==anatomy.MODEL_DIGEST and
                    str(originals['source'])==person['sha256'],'Wrong original volume')
        require(list(raw.shape)==person['shape'] and raw.dtype==np.float32 and
                labels.dtype==np.uint8 and labels.shape==raw.shape and pixels(raw)==key,
                'Unexpected label or pixel order')
        for trial in range(7):
            j = (trial-1)//2 if trial else None
            side = None if j is None else j*2+((j+rank)&1)
            pad = trial in (2,4,6)
            expected = dict(rank=rank,cache=person['cache'],tensor=person['tensor'],
                            axis=j,mode=ARMS[pad] if trial else 'clean',method=code(method))
            filename = folder/f'{rank:02}_{trial}.json'
            require(not filename.is_symlink() and complete['files'][filename.name]==digest(filename),
                    'Different receipt')
            record = read(filename)
            check_tree(expected,record['key'])
            require(record['checksum']==code(dict(data=record['data'],key=expected)),
                    'Changed measured record')
            checks.append(challenge(record['data'],raw,labels,rank,side,pad))
        print('L12 · confirmed source geometry and receipts',rank+1,'of 32',flush=True)
    recreated = recheck(checks)
    tested = check_tree(recreated,output['summary'])
    require(read(folder/'summary.json')==output and digest(folder/'complete.json')==control['source'],
            'Summary changed')
    write_json(folder/'recheck.json', dict(source=digest(folder/'summary.json'),audit=digest(here),
              fields=tested,pairs=96,trials=len(checks),masks=sum('dice' in v for v in checks),
              resamples=10000,method=control))
    print('Reproduced 96 pairs, 10,000 participant resamples and',tested,'summary fields.')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    verify(cli.parse_args().root)
