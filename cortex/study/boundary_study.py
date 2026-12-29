"""WHV-L8. Inspect fixed masks and replay the original margin warning without scoring."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from cortex import geometry, anatomy, scan
from cortex.study import (brainlat_prepare as prep, center_capture as archive,
                          harmony_prepare, boundary_loss as study, brainlat_audit)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

PLAN = Path(__file__).resolve().parents[2]/'docs/whole-volume/boundary-study.md'
FOLDER = 'boundary-study'
REASON = 'Brain tissue reaches the scan margin. Check for incomplete coverage.'
STAGES = ('accepted','margin')


def reason(row):
    if row['accepted']:
        return 'accepted'
    if row['stage']=='intake':
        return 'intake'
    require(row['stage']=='anatomy','Unknown exclusion')
    return 'margin' if row['failure']==REASON else 'other'


def method(root):
    return dict(plan=digest(PLAN),runner=digest(Path(__file__)),
                source=digest(root/prep.INPUT/'index.json'),
                fields=digest(root/archive.FOLDER/'index.json'),
                estimator=anatomy.MODEL_DIGEST,
                modules={x.__name__:digest(Path(x.__file__)) for x in (
                    geometry,anatomy,scan,prep,archive,harmony_prepare,study,brainlat_audit)})


def observe(root,entry):
    origin = entry['origin']
    require(reason(entry)=='margin' and origin['center'] in prep.GROUPS[1:]
            and not origin['issues'], 'Unexpected margin source')
    f = root/'bl-development'/'images'/f"{origin['index']:04}.nii"
    require(not f.is_symlink() and digest(f)==origin['digest'], 'Unsupported margin input')
    image = brainlat_audit.verify_header(f)
    raw,frame = harmony_prepare.volume(f)
    require(raw.shape[0]==image.shape[2], 'Volume orientation changed')
    structures = scan.isolate(raw,frame)
    labels = structures.original_labels
    try:
        geometry.prepare(raw,labels,frame)
    except ValueError as err:
        require(str(err)==REASON, 'Different rejection on replay')
    else:
        raise ValueError('Replayed scan no longer triggers the original warning')
    return labels,frame


def analyze(root,entry,receipt):
    valid = entry['accepted']
    if valid:
        require(receipt is not None, 'No source label receipt')
        labels,frame,_,_ = archive.load(root/archive.FOLDER/'fields',entry,receipt)
    else:
        require(receipt is None, 'Unexpected labels on failed case')
        labels,frame = observe(root,entry)
    result = study.measure(labels,frame,valid)
    return dict(index=entry['i'],accepted=valid,summary=result)


def source(root):
    rows = prep.validate(root,verify=False)
    records = archive.verify(root,rows)
    require(len(rows)==len(records)==281 and study.THRESHOLD==180. and study.LOSSES==(1,10,50),
            'Wrong inputs or loss specification')
    return rows,records


def pathway(rows):
    report = {}
    for label,title in ((1,'AD'),(0,'CN')):
        records = [r for r in rows if r['origin']['y']==label]
        steps = [reason(r) for r in records]
        n = len(steps)
        passed = steps.count('accepted')
        eligible = n-steps.count('intake')
        require(n>0 and 0<=passed<=eligible<=n, 'Missing pathway class')
        report[title] = dict(n=n,eligible=eligible,
                             **{k:steps.count(k) for k in ('accepted','intake','margin','other')},
                             attainable=passed/n,
                             after_intake=passed/eligible if eligible else None)
    require(len(rows)==sum(v['n'] for v in report.values()), 'Unaccounted class')
    return report


def stage(root,name):
    require(name in STAGES,'Unknown boundary experiment')
    base = root/FOLDER
    dest = base/name
    require(not base.is_symlink() and not dest.is_symlink(),'Unexpected output path')
    private(dest)
    rows,receipts = source(root)
    signature = method(root)
    archive.store(base/'method.json',signature)
    reference = digest(base/'method.json')
    plans = [r['i'] for r in rows if reason(r)==name]
    receipts_out = {}
    for step,i in enumerate(plans,1):
        path = dest/f'{i:03}.json'
        require(not path.is_symlink(),'Unexpected output link')
        if not path.exists():
            value = analyze(root,rows[i],receipts[i])
            archive.store(path,dict(method=reference,**value))
        obs = read(path)
        require(obs['index']==i and obs['accepted'] is (name=='accepted') and
                obs['method']==reference and obs['summary']['eligible']==obs['accepted'],
                'Incorrect or out of date observation')
        receipts_out[str(i)] = digest(path)
        if name=='margin' or step%25==0 or step==len(plans):
            print('Boundary',name,step,'of',len(plans),flush=True)
    require(signature==method(root),'Configuration drift during analysis')
    archive.store(base/(name+'.json'),dict(method=reference,records=receipts_out))


def verified(root,rows):
    rootdir = root/FOLDER
    require(not rootdir.is_symlink() and not (rootdir/'method.json').is_symlink() and
            read(rootdir/'method.json')==method(root),'Changed observation method')
    key = digest(rootdir/'method.json')
    tables = {}
    for k in STAGES:
        dest = rootdir/k
        record = rootdir/(k+'.json')
        require(not dest.is_symlink() and not record.is_symlink(), 'Unsupported archive link')
        group = read(record)
        expected = {r['i'] for r in rows if reason(r)==k}
        require(group['method']==key and set(group['records'])=={str(i) for i in expected} and
                {p.name for p in dest.iterdir()}=={f'{i:03}.json' for i in expected},
                'Unexpected boundary records')
        for i in sorted(expected):
            path = dest/f'{i:03}.json'
            require(not path.is_symlink() and digest(path)==group['records'][str(i)],
                    'Changed boundary record')
            v = read(path)
            require(v['method']==key and v['index']==i and rows[i]['i']==i and
                    v['summary']['eligible']==v['accepted']==rows[i]['accepted'] and i not in tables,
                    'Boundary source mismatch')
            tables[i] = v['summary']
    return tables


def report(rows,tables):
    groups = {}
    for name in ('all',*prep.GROUPS):
        v = [r for r in rows if name=='all' or r['origin']['center']==name]
        eligible = [r['i'] for r in v if reason(r) in STAGES]
        require(all(i in tables and tables[i]['eligible']==rows[i]['accepted'] for i in eligible),
                'Missing safety result')
        fields = [tables[i] for i in eligible]
        groups[name] = dict(flow=pathway(v),measures=study.summarize(fields))
    return groups


def finalize(root):
    base = root/FOLDER
    rows,_ = source(root)
    tables = verified(root,rows)
    summary = report(rows,tables)
    require(set(tables)=={i for i,r in enumerate(rows) if reason(r) in STAGES},'Incomplete comparison')
    item = dict(files={k:digest(base/(k+'.json')) for k in ('method',*STAGES)},groups=summary)
    archive.store(base/'summary.json',item)
    totals = summary['all']['measures']
    print('Checked',totals['examined'],'original fields and',
          sum(v['crops'] for v in totals['challenges']),'controlled cuts.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('action',choices=(*STAGES,'report'))
    args = cli.parse_args()
    os.umask(0o077)
    if args.action=='report':
        finalize(args.root)
    else:
        stage(args.root,args.action)
