"""WHV-L12. Count complete, halted and unavailable preparations with paired controls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
from statistics import fmean, median

import numpy as np

from cortex.study import coverage_experiment as experiment, coverage_replay as replay
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

DRAWS = 10000
SEED = 120096
FACES = sum(replay.SIDES, ())
OUTCOMES = {'prepared'} | set(replay.REASONS.values())
MEASURES = ('depth', 'loss', 'dice', 'agreement', 'volume_change', 'padding', 'at_cut',
            'cut_reference', 'outer', 'variable')


def valid_counts(numbers, bounds):
    return len(numbers)==len(bounds) and all(type(x) is int and 0<=x<=limit
                                            for x,limit in zip(numbers, bounds, strict=True))


def inspect(rank, data):
    """Flatten only measurements. The two paired images have identical retained pixels."""
    geometry, output, proof = (data[name] for name in ('geometry','output','proof'))
    shape = data['shape']
    mode = geometry['mode']
    face = geometry.get('face')
    reason = output['outcome']
    require(mode in replay.MODES and reason in OUTCOMES and len(shape)==3 and
            all(type(i) is int and i>0 for i in shape), 'Unrecognized preparation receipt')
    limits = [prod(shape)//s for s in shape for _ in range(2)]
    require(valid_counts(proof['fixed'],limits) and
            proof['fixed_warning'] is (max(proof['fixed'])>=replay.LIMIT), 'Bad reference contact')
    obs = dict(person=rank, mode=mode, side=face, reason=reason, fixed=proof['fixed_warning'],
               prepared=reason=='prepared')
    retained = prod(shape)
    direction = None
    if mode=='clean':
        require(geometry=={'mode':'clean'} and obs['prepared'] and not obs['fixed'],
                'Expected a reproducible clean preparation')
    else:
        axis = geometry['axis']
        direction = 2*axis+(axis+rank)%2
        require(axis in range(3) and FACES[direction]==face and geometry['high'] is bool(direction%2)
                and 0<=100*geometry['prior']<geometry['original']<=100*geometry['removed']
                and geometry['removed']<geometry['original'] and geometry['depth']>0,
                'Unexpected side, depth or loss')
        obs.update(depth=geometry['depth'], loss=geometry['removed']/geometry['original'],
                   cut_reference=proof['fixed'][direction])
        if mode=='padded':
            retained -= obs['depth']*limits[direction]
            require(obs['cut_reference']==0 and retained>0, 'Invalid padded face')
    m = output['metrics']
    if m is None:
        require(set(proof)=={'fixed','fixed_warning'} and reason not in ('prepared','margin'),
                'Missing tissue estimates')
        return obs
    require(proof['inspected']==sum(proof['histogram'].values())==retained and
            valid_counts(m['current'],limits) and m['alert'] is (max(m['current'])>=replay.LIMIT),
            'Incorrect extent or outer area')
    if reason in ('prepared','margin'):
        require(m['alert'] is (reason=='margin'), 'Margin and preparation disagree')
    require(0<m['kept']<=retained and 0<=m['estimated']<=retained and
            0<=m['padding']<=prod(shape)-retained and
            0<=m['identical']<=m['overlap']<=min(m['kept'], m['estimated']) and
            0<=m['agreement']<=1 and 0<=m['dice']<=1, 'Invalid mask comparison')
    if direction is None:
        require(m['at_cut'] is None and m['kept']==m['estimated']==m['identical']
                and m['current']==proof['fixed'], 'Reference label drift')
    else:
        require(m['kept']==geometry['original']-geometry['removed'] and
                0<=m['at_cut']<=limits[direction], 'Incorrect area in retained region')
        if mode=='short':
            require(m['current'][direction]==m['at_cut'], 'New and outer face disagree')
    require(len(m['border'])==6, 'Missing border scan')
    contacts = []
    for j, edge in enumerate(m['border']):
        if edge is None:
            continue
        n = shape[j//2]
        first = edge['first']
        width = min(3, first+1 if j%2 else n-first)
        require(0<=first<n and valid_counts(edge['areas'], [limits[j]]*width),
                'Bad nonconstant border profile')
        contacts.append(max(edge['areas']))
    variable = max(contacts) if len(contacts)==6 else None
    require(m['candidate'] is (None if variable is None else variable>=replay.LIMIT),
            'Border rule changed')
    obs.update({k:m[k] for k in ('dice','agreement','volume_change','padding','at_cut','candidate')})
    obs.update(outer=max(m['current']),variable=variable, alert=m['alert'])
    return obs


def check_pair(clean, short, pad, axis):
    s,p = short['geometry'],pad['geometry']
    shape = clean['shape'].copy()
    shape[axis] -= s['depth']
    require(s['mode']=='short' and p==dict(s,mode='padded') and s['axis']==axis and
            clean['shape']==pad['shape'] and shape==short['shape'] and
            clean['retained']==clean['input'] and short['retained']==pad['retained']==short['input'],
            'Different removal, geometry, or retained pixels')
    require(s['original']==clean['output']['metrics']['kept'], 'Original count changed')
    j = 2*axis+int(s['high'])
    require(all(a==b for k,(a,b) in enumerate(zip(short['proof']['fixed'],pad['proof']['fixed'],
                                                 strict=True)) if k!=j),
            'Different orthogonal or opposite reference face')


def gather(root):
    folder = root/experiment.FOLDER
    stamp, roster = experiment.identity(root)
    link = read(folder/'complete.json')
    require(read(folder/'method.json')==stamp and link['method']==digest(folder/'method.json'),
            'Unrecognized preparation method')
    rows, receipts = [], {}
    for rank, (_,person) in enumerate(roster):
        items = []
        for j, (axis,mode) in enumerate(experiment.CONDITIONS):
            path = experiment.entry(folder,rank,j)
            key = experiment.key_for(stamp,rank,person,axis,mode)
            data = experiment.load(path,key)
            receipts[path.name] = digest(path)
            require(data['geometry']['mode']==mode and data['geometry'].get('axis')==axis,
                    'Wrong preparation in receipt')
            items.append(data)
            rows.append(inspect(rank,data))
        require(items[0]['input']==person['pixel'] and items[0]['shape']==person['shape'],
                'Changed clean input')
        for axis in range(3):
            check_pair(items[0],items[1+2*axis],items[2+2*axis],axis)
    require(len(rows)==len(receipts)==224 and receipts==link['files'] and
            set(receipts)=={p.name for p in folder.glob('??_?.json')}, 'Missing or changed receipts')
    return rows


def distribution(values):
    if not values:
        return {'n':0}
    return dict(n=len(values),mean=fmean(values),median=median(values),
                minimum=min(values),maximum=max(values))


def grouped(rows):
    """Descriptive counts use trials. Person counts deduplicate axes."""
    available = [r for r in rows if 'dice' in r]
    classified = [r for r in rows if r.get('candidate') is not None]
    complete = [r for r in rows if r['prepared']]
    covered = [r for r in classified if r['prepared']]
    reasons = Counter(r['reason'] for r in rows)
    stats = {name:distribution([r[name] for r in rows if r.get(name) is not None]) for name in MEASURES}
    return dict(n=len(rows), people=len({r['person'] for r in rows}), outcome=dict(reasons),
                prepared=len(complete), any_prepared=len({r['person'] for r in complete}),
                any_stopped=len({r['person'] for r in rows if not r['prepared']}),
                fixed=sum(r['fixed'] for r in rows), masks=len(available),
                outer_alert=sum(r['alert'] for r in available),
                newly_occupied=sum(r['padding']>0 for r in available),
                checked=len(classified), candidate=sum(r['candidate'] for r in classified),
                checked_prepared=len(covered), flagged_prepared=sum(r['candidate'] for r in covered),
                measures=stats)


def paired(short,padded,expected):
    a,b = ({(r['person'],r['side']):r['prepared'] for r in arm} for arm in (short,padded))
    require(len(a)==len(b)==len(short)==len(padded)==expected and set(a)==set(b),
            'Missing, duplicate or unmatched trials')
    counts = dict(both=0,short_only=0,padded_only=0,neither=0)
    for k in a:
        term = ('neither','short_only','padded_only','both')[int(a[k])+2*int(b[k])]
        counts[term] += 1
    return counts


def contrasts(rows):
    by_person = defaultdict(lambda: {'short':{},'padded':{}})
    for r in rows:
        if r['mode']=='clean':
            continue
        arm = by_person[r['person']][r['mode']]
        require(r['side'] not in arm, 'Repeated direction')
        arm[r['side']] = r['prepared']
    require(set(by_person)==set(range(32)), 'Expected 32 people')
    delta = []
    for i, info in sorted(by_person.items()):
        expected = {FACES[2*j+(i+j)%2] for j in range(3)}
        require(set(info['short'])==set(info['padded'])==expected, 'Incomplete person')
        delta.append(sum(info['padded'].values())-sum(info['short'].values()))
    values = np.asarray(delta,dtype=int)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(0,32,size=(DRAWS,32))
    estimates = values[draws].sum(1)/96
    return dict(n=32, positive=int((values>0).sum()),negative=int((values<0).sum()),
                tied=int((values==0).sum()),difference=sum(delta)/96,
                ci=np.percentile(estimates,[2.5,97.5],method='linear').tolist())


def summarize(rows):
    require(len(rows)==224 and {r['mode'] for r in rows}==set(replay.MODES), 'Incomplete design')
    clean = [r for r in rows if r['mode']=='clean']
    require(len(clean)==len({r['person'] for r in clean})==32 and all(r['prepared'] for r in clean),
            'Missing or failed clean preparation')
    arms = {k:[r for r in rows if r['mode']==k] for k in ('short','padded')}
    groups = {}
    for side in ('all',*FACES):
        n = 96 if side=='all' else 16
        a,b = ([r for r in v if side=='all' or r['side']==side] for v in arms.values())
        groups[side] = dict(short=grouped(a),padded=grouped(b),pairs=paired(a,b,n))
    effect = contrasts(rows)
    require(effect['difference']==(groups['all']['padded']['prepared']-
                                   groups['all']['short']['prepared'])/96,
            'Inconsistent paired effect')
    return dict(clean=grouped(clean), groups=groups, effect=effect)


def report(root):
    folder = root/experiment.FOLDER
    private(folder)
    control = dict(study='WHV-L12',source=digest(folder/'complete.json'),
                   plan=digest(experiment.PLAN),analysis=digest(Path(__file__)),draws=DRAWS,seed=SEED)
    result = summarize(gather(root))
    require(control['source']==digest(folder/'complete.json'), 'Changed during summary')
    write_json(folder/'summary.json',dict(method=control,summary=result))
    print('Summarized 32 clean inputs, 96 pairs and six directions. No disease scores.')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root',type=Path)
    report(cli.parse_args().root)
