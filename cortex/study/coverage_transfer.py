"""WHV-L19. Compare original, empty and faintly noisy margins on new scanner inputs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
import scipy

from cortex import anatomy, geometry, scan
from cortex.study import coverage_replay as trial, harmony_prepare as source
from cortex.study.brainlat_release import packed, sha, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


OUT = 'coverage-transfer'
PLAN = Path(__file__).resolve().parents[2]/'docs'/'whole-volume'/'coverage-transfer.md'
MODES = ('clean','zero','noise')
RULES = ('outer','variable','quiet')
LIMIT = 180.


def roster(records):
    groups = defaultdict(list)
    for i,t in enumerate(records):
        if t['run']==1:
            groups[t['participant']].append(i)
    allocated = []
    for person,code in enumerate(sorted(groups)):
        ids = sorted(groups[code],key=lambda i:records[i]['digest'])
        require(len(ids)==len({records[i]['scanner'] for i in ids})==
                len({records[i]['digest'] for i in ids})==6, 'Incomplete volunteer')
        for face,i in enumerate(ids):
            require(type(records[i]['accepted']) is bool,'Missing acceptance status')
            allocated.append(dict(index=i,person=person,face=face,eligible=records[i]['accepted']))
    return allocated


def manifest(root):
    home = root/'harmony'
    tensors = root/'harmony-tensors'
    data = read(tensors/'index.json')
    version = dict(release=digest(home/'inventory.json'), geometry=digest(Path(geometry.__file__)),
                   scan=digest(Path(scan.__file__)),atlas=anatomy.MODEL_DIGEST,
                   segmentation=digest(Path(anatomy.__file__)),prepare=digest(Path(source.__file__)))
    require(version==data['method']==read(tensors/'method.json') and
            digest(anatomy.MODEL)==version['atlas'], 'Original acquisition method changed')
    records = data['scans']
    for i,(r,initial) in enumerate(zip(records,source.audit(home),strict=True)):
        if initial['run']!=1:
            require(r['run']!=1,'Wrong scanner run')
            continue
        path = tensors/f'{i:03}.json'
        f = tensors/f'{i:03}.npz'
        require(not path.is_symlink() and not f.is_symlink() and read(path)==r
                and all(r[k]==v for k,v in initial.items()),'Mismatched scanner record')
        if r['accepted']:
            require(digest(f)==r['hash'],'Unexpected acquisition tensor')
        else:
            require(not f.exists() and trial.REASONS.get(r['failure'])=='margin',
                    'Unexpected original rejection')
    schedule = roster(records)
    require(len(schedule)==120 and sum(v['eligible'] for v in schedule)==109 and
            Counter(v['face'] for v in schedule)=={i:20 for i in range(6)},
            'Wrong first-run allocation')
    spec = dict(study='WHV-L19',protocol=digest(PLAN),software=digest(Path(__file__)),
                upstream=version,images=digest(tensors/'index.json'),assignments=sha(packed(schedule)),
                comparison=digest(Path(trial.__file__)),versions=[np.__version__,scipy.__version__,
                                                                 ort.__version__])
    return schedule,records,spec


def reopen(root,r):
    base = root/'harmony/images'
    path = base/r['file']
    require(r['run']==1 and r['accepted'] and not path.is_symlink() and
            path.resolve().is_relative_to(base.resolve()) and digest(path)==r['digest'],
            'Cannot read unverified or failed acquisition')
    x,m = source.volume(path)
    require(x.dtype==np.float32 and np.isfinite(x).all() and x.ndim==3,'Invalid T1 data')
    return x,m


def altered(x,plan,mode):
    require(mode in MODES and x.ndim==3 and x.dtype==np.float32 and
            np.isfinite(x).all(), 'Invalid padding input')
    if mode=='clean':
        return x
    axis = plan['face']//2
    n = plan['cut']['depth']
    require(0<n<x.shape[axis],'Invalid removed interval')
    y = x.copy()
    section = np.moveaxis(y,axis,0)
    part = section[-n:] if plan['face']%2 else section[:n]
    if mode=='zero':
        part.fill(0.)
    else:
        low,high = np.percentile(x,[.1,99.9],method='linear')
        require(high>low,'No original contrast')
        rng = np.random.Generator(np.random.PCG64(190031+plan['index']))
        part[:] = rng.uniform(0.,.002*float(high-low),size=part.shape)
    return y


def markers(x,labels,matrix):
    sizes = geometry.verify(matrix)
    require(x.shape==labels.shape and x.ndim==3 and x.dtype==np.float32 and
            labels.dtype==np.uint8 and np.isfinite(x).all(),'Bad image for margin test')
    scale = float(np.ptp(np.percentile(x,[.1,99.9],method='linear')))
    measurements = []
    for axis in range(3):
        other = tuple(k for k in range(3) if k!=axis)
        span = x.max(axis=other).astype('d')-x.min(axis=other).astype('d')
        profile = np.count_nonzero(labels,axis=other)
        area = float(np.prod(sizes)/sizes[axis])
        for step in (1,-1):
            r = dict(outer=dict(depth=0,pixels=int(profile[::step][0])))
            for kind,limit in [('variable',0.),('quiet',.01*scale)]:
                inside = np.flatnonzero(span[::step]>limit)
                r[kind] = None
                if len(inside):
                    d = int(inside[0])
                    r[kind] = dict(depth=d,pixels=int(max(profile[::step][d:d+3])))
            measurements.append(dict(area=area,tests=r))
    flags = {}
    for k in RULES:
        values = [v['tests'][k] for v in measurements]
        flags[k] = None if None in values else any(t['pixels']*v['area']>=LIMIT
                      for v,t in zip(measurements,values,strict=True))
    return dict(scale=scale,faces=measurements,flags=flags)


def process(x,m):
    labels = case = None
    try:
        structures = scan.isolate(x,m)
        labels = structures.original_labels
        case = geometry.prepare(x,labels,m)
        state = 'prepared'
    except ValueError as problem:
        if str(problem) not in trial.REASONS:
            raise
        state = trial.REASONS[str(problem)]
    record = None if labels is None else markers(x,labels,m)
    if state in ('prepared','margin'):
        require(record is not None and record['flags']['outer']==(state=='margin'),
                'Ordinary margin check changed')
    return state,record,labels,case


def check_prior(root,plan,row,case):
    p = root/'harmony-tensors'/f"{plan['index']:03}.npz"
    require(case is not None and case.coverage==row['coverage'] and digest(p)==row['hash'],
            'Original support changed')
    with np.load(p,allow_pickle=False) as z:
        require(np.array_equal(case.features,z['x']) and
                np.array_equal(case.projector.grid,z['grid']), 'Original tensor did not reproduce')


def paths(folder,index,mode):
    require(0<=index<165 and mode in MODES,'Invalid acquisition position')
    f = folder/f'{index:03}-{mode}.npz'
    log = f.with_suffix('.json')
    require(not f.is_symlink() and not log.is_symlink(),'Linked output')
    return f,log


def save_labels(f,labels):
    if labels is None:
        require(not f.exists(),'Labels stored for unsupported input')
        return None
    b = BytesIO()
    np.savez_compressed(b,labels=labels)
    store(f,b.getvalue())
    return digest(f)


def verify(folder,plan,mode,version):
    target,log = paths(folder,plan['index'],mode)
    record = read(log)
    require(plan['eligible'] and record['plan']==plan and record['mode']==mode and
            record['method']==version and record['outcome'] in {'prepared',*trial.REASONS.values()},
            'Wrong condition record')
    if record['measures'] is None:
        require(record['labels'] is None and not target.exists() and record['outcome']!='prepared',
                'Missing supported mask')
    else:
        require(target.stat().st_size<100_000_000 and digest(target)==record['labels'],
                'Changed estimated mask')
    return record


def sample(root,choice,row,version):
    folder = root/OUT
    idx = choice['index']
    current = dict(choice)
    raw = matrix = None
    records = []
    for mode in MODES:
        start = time.monotonic()
        f,log = paths(folder,idx,mode)
        if not log.exists():
            if raw is None:
                raw,matrix = reopen(root,row)
            x = altered(raw,current,mode)
            outcome,info,labels,case = process(x,matrix)
            if mode=='clean':
                check_prior(root,current,row,case)
            key = save_labels(f,labels)
            item = dict(mode=mode,method=version,plan=current,outcome=outcome,
                        labels=key,measures=info,pixels=trial.fingerprint(x))
            store(log,packed(item))
            del x,labels,case
            print('L19 · recorded',mode,'·',round(time.monotonic()-start,1),'s',flush=True)
        checked = verify(folder,current,mode,version)
        records.append(digest(log))
        if mode=='clean':
            require(checked['outcome']=='prepared', 'Clean replay failed')
            with np.load(f,allow_pickle=False) as z:
                current['cut'] = trial.depth(z['labels'],choice['face']//2,bool(choice['face']%2))
    return records


def run(root):
    folder = root/OUT
    require(not folder.is_symlink(),'Linked study root')
    private(folder)
    schedule,records,spec = manifest(root)
    stamp = folder/'method.json'
    store(stamp,packed(spec))
    version = digest(stamp)
    items = []
    for j,choice in enumerate(schedule,1):
        i = choice['index']
        proof = None
        if choice['eligible']:
            proof = sample(root,choice,records[i],version)
        else:
            for mode in MODES:
                require(not any(p.exists() for p in paths(folder,i,mode)),'Processed rejected source')
        items.append(dict(**choice,receipts=proof))
        print('L19 · acquisition groups',j,'of',len(schedule),flush=True)
    require(manifest(root)==(schedule,records,spec) and version==digest(stamp),
            'Intake changed during transfer')
    store(folder/'complete.json',packed(dict(method=version,records=items)))
    print('L19 · complete, original and paired altered versions retained in private receipts')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
