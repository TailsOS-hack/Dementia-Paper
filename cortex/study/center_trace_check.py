"""WHV-L1S. Rebuild all three native-plane tables from sealed observations."""
from __future__ import annotations

import argparse
from collections import Counter
import math
import os
from pathlib import Path
from statistics import median

from nibabel.orientations import io_orientation
import numpy as np

from cortex.study import (center_audit as audit, center_capture, center_experiments as ex,
                          center_lock, center_planes, center_train)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

DIRECTIONS = ('SI','AP','RL')
FLOOR = 1.e-12


def read_source(root, module):
    where = root/module.FOLDER
    src = where/'summary.json'
    require(not any(p.is_symlink() for p in (where,src,where/'method.json')), 'Unsafe audit input')
    doc = read(src)
    require(doc['method']==read(where/'method.json')==module.signature(root), 'Stale method')
    plan,_,rows,raw = center_lock.verify(root,root/center_train.FOLDER)
    require(len(rows)==len(raw)==281 and
            {p.name for p in where.glob('[0-9]*.json')}=={f'{j:03}.json' for j in range(len(rows))},
            'Unexpected set of observations')
    data = []
    for i,row in enumerate(rows):
        item = where/f'{i:03}.json'
        require(not item.is_symlink() and row['i']==i, 'Bad audit sequence')
        r = read(item)
        h,d = r['header'],r['result']
        center = row['origin']['center']
        mask = 7-audit.BITS[center]
        require(h['i']==i and h['source']==ex.canonical(row) and h['group']==center and
                h['mask']==mask and h['scores']==ex.canonical(raw[i][str(mask)]) and
                r['check']==ex.canonical(d) and d['accepted'] is row['accepted'],
                'Score, membership or field changed')
        if not row['accepted']:
            require(d==dict(accepted=False,failure=row['failure']), 'Missing exclusion')
        data.append(r)
    return doc,rows,data,plan['calibrations'],raw


def check_one(row,obs,stamp,rules):
    """Recover assignment of directions and enforce the three-axis invariants."""
    require(stamp['key']==row['segmentation'], 'Mismatched segmentation')
    physical = io_orientation(np.linalg.solve(row['grid'],stamp['frame']))[:,0].astype(int)
    require(sorted(physical)==[0,1,2], 'Invalid frame orientation')
    axes = [dict(physical=DIRECTIONS[i],brain=b,acquired=n) for i,b,n in
            zip(physical,row['brain_axes'],row['shape'],strict=True)]
    require(obs['axes']==axes and obs['interval'] is (row['coverage']['integration']=='interval') and
            all(0<t['brain']<=t['acquired'] for t in axes), 'Original axes do not match')
    have = {k for k in audit.NEURAL if rules[k]['slope'] is not None}
    require(set(obs['results'])==have and set(obs['decisions'])==set(audit.NEURAL),
            'Inconsistent calibration fields')
    for k in audit.NEURAL:
        call = rules[k]['threshold'] is not None
        require(obs['decisions'][k] is call and (k in have or not call), 'Unverified cutoff')
        if k not in have:
            continue
        fields = obs['results'][k]
        for axis,d in zip(axes,fields,strict=True):
            n = axis['brain']
            m,t,a = d['active'],d['total'],d['frames_for_90']
            require(type(m) is int and 0<=m<=n and math.isfinite(t) and t>=0 and
                    math.isclose(t,fields[0]['total'],abs_tol=FLOOR,rel_tol=1.e-11) and
                    math.isfinite(d['error']) and d['error']>=0 and 0<=d['scaled_error']<=5e-6,
                    'Derivative mass, error or plane count changed')
            if m==0:
                require(a is None and t<=n*FLOOR, 'Invalid silent trace')
            else:
                require(t>m*FLOOR and type(a) is int and 1<=a<=n, 'Invalid concentration')
    return len(have)


def by_axis(entries,k,axis,result):
    recorded = []
    all_frames = 0
    tissue = 0
    for r in entries:
        i = 0 if axis=='stack' else next(j for j,z in enumerate(r['axes']) if z['physical']==axis)
        info = r['axes'][i]
        all_frames += info['acquired']
        tissue += info['brain']
        if k in r['results']:
            recorded.append((info['brain'],r['results'][k][i]))
    valid = [(n,d) for n,d in recorded if d['active']]
    expected = dict(n=len(entries),failed=len(entries)-len(recorded),planes=all_frames,
                    zero=len(recorded)-len(valid),tissue_planes=tissue,
                    evaluable_planes=sum(n for n,_ in recorded),
                    active_planes=sum(d['active'] for _,d in recorded),
                    all_active_scans=sum(d['active']==n for n,d in recorded))
    for name,v in expected.items():
        require(result[name]==v, 'Changed plane denominator or activity')
    for name,v in [('median_norm',[d['total'] for _,d in recorded]),
                   ('median_fraction',[d['active']/n for n,d in recorded]),
                   ('median_frames_for_90',[d['frames_for_90'] for _,d in valid]),
                   ('median_fraction_for_90',[d['frames_for_90']/n for n,d in valid])]:
        audit.equal(result[name],median(v) if v else None)
    for name,key in [('max_abs_error','error'),('maximum_relative_error','scaled_error')]:
        audit.equal(result[name],max((d[key] for _,d in recorded),default=None))


def verify_group(observed,table):
    scans = [r for r in observed if r['accepted']]
    count = len(scans)
    require((len(observed),count,len(observed)-count,sum(r['interval'] for r in scans))==
            tuple(table[k] for k in ('planned','accepted','excluded','aligned')) and
            table['stack_axis']==dict(Counter(r['axes'][0]['physical'] for r in scans)) and
            set(table['models'])==set(audit.NEURAL), 'Different stack or group')
    for k,record in table['models'].items():
        scored = sum(k in d['results'] for d in scans)
        decision = sum(d['decisions'][k] for d in scans)
        require((record['scores'],record['uncalibrated'],record['decisions'])==
                (scored,count-scored,decision), 'Wrong call availability')
        for key in ('stack',*DIRECTIONS):
            by_axis(scans,k,key,record[key])


def check(doc,rows,observations,rules,receipts):
    groups = {c:[] for c in audit.GROUPS}
    replays = profiles = 0
    seen = Counter()
    for row,obs,stamp in zip(rows,observations,receipts,strict=True):
        c = row['origin']['center']
        h,r = obs['header'],obs['result']
        groups[c].append(r)
        replay = False
        require(h['labels']==stamp and row['accepted'] is (stamp is not None),
                'Archived field mismatch')
        if stamp is None:
            require(r==dict(accepted=False,failure=row['failure']), 'Unverified exclusion')
        else:
            tag = (c,row['coverage']['integration'])
            seen[tag] += 1
            replay = seen[tag]==1 or seen[tag]%10==0
            profiles += check_one(row,r,stamp,rules[str(7-audit.BITS[c])]['models'])
        require(h['replay'] is replay, 'Reference subsample changed')
        replays += int(replay)
    require(doc['observations']==ex.canonical(groups) and doc['replay']==replays and
            set(doc['groups'])==set(groups), 'Group observations changed')
    for c,entries in groups.items():
        verify_group(entries,doc['groups'][c])
    verify_group([v['result'] for v in observations],doc['overall'])
    return dict(records=len(rows),accepted=sum(seen.values()),stack_replays=replays,
                scored_volumes=profiles,axis_profiles=3*profiles,
                plane_tables=4*len(audit.NEURAL)*(1+len(groups)))


def save(root,module,checker,doc,results,records):
    where = root/module.FOLDER
    source = where/'summary.json'
    require(read(source)==doc and module.signature(root)==doc['method'], 'Report changed')
    obs = {}
    files = sorted(where.glob('[0-9]*.json'))
    require(len(files)==len(records), 'Changed number of observations')
    for j,(path,entry) in enumerate(zip(files,records,strict=True)):
        require(not path.is_symlink() and path.name==f'{j:03}.json' and read(path)==entry,
                'Observation changed during audit')
        obs[path.name] = digest(path)
    receipt = dict(**results,source=digest(source),checker=digest(Path(checker)),
                   reconstruction=digest(Path(audit.__file__)),io=digest(Path(__file__)),
                   records_digest=ex.canonical(obs))
    ex.pin(where/'recheck.json',receipt)
    print('Verified',module.FOLDER,results)


def run(root):
    doc,rows,obs,cal,_ = read_source(root,center_planes)
    results = check(doc,rows,obs,cal,center_capture.verify(root,rows))
    save(root,center_planes,__file__,doc,results,obs)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    os.umask(0o077)
    run(cli.parse_args().root)
