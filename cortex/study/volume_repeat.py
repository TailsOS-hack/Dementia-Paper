"""WHV-V6. A separate extension of the existing paired mask check on a fixed roster."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as ort

from cortex import anatomy, geometry, scan
from cortex.study import paired_masks as prior, paired_anatomy_audit as audit
from cortex.study import volume_buffer as buffer
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


PLAN = prior.SPEC.with_name('volume-memory.md')
OUT = 'volume-memory'


def environment():
    """Private distinction between the two local installations. No path in the receipt."""
    return hashlib.sha256(str(Path(sys.prefix).resolve()).encode()).hexdigest()


def directory(p):
    require(not p.is_symlink(), 'Linked output directory')
    private(p)
    require(p.is_dir() and p.stat().st_mode & 0o077 == 0, 'Private output directory needed')
    return p


def selection(entries):
    require(len(entries)==len(prior.SCHEDULE), 'Wrong number of V3 outcomes')
    accepted = {field:[] for field in prior.release.FIELDS}
    rejected = []
    for pair, row in zip(prior.SCHEDULE, entries, strict=True):
        require(prior.key(*pair)==row['name'] and type(row['accepted']) is bool,
                'V3 record mismatch')
        if row['accepted']:
            accepted[pair[1]].append(pair)
        else:
            require(pair[1]=='3t' and row['failure']=='segmentation', 'Unexpected missing input')
            rejected.append(pair)
    require(len(rejected)==4 and all(len(r)>=2 for r in accepted.values()), 'Unexpected V3 flow')
    anchors = [q for group in accepted.values() for q in (group[0], group[-1])]
    return anchors, rejected


def source(root):
    src, baseline, receipt, meta = prior.verified(root)
    rows, complete = prior.completion(baseline, receipt)
    require(complete == read(baseline/'complete.json'), 'Incomplete initial mask check')
    a = root/'paired-overlap'/'recheck.json'
    proof = read(a)
    require(proof['cases']==40 and proof['statistics']==63 and proof['method']==digest(Path(audit.__file__))
            and proof['outcome']==digest(a.with_name('summary.json')), 'Original results not verified')
    methods = {s.__name__:digest(Path(s.__file__)) for s in (buffer, anatomy, prior, scan, geometry)}
    identity = dict(protocol=digest(PLAN), base=digest(baseline/'complete.json'), frames=receipt,
                    code=digest(Path(__file__)), methods=methods, prior=digest(a),
                    weights=digest(anatomy.MODEL), runtime=ort.__version__,
                    numpy=np.__version__, threads=min(6,os.cpu_count() or 1))
    require(identity['weights']==anatomy.MODEL_DIGEST, 'Wrong weights')
    return src, baseline, meta, rows, identity


def save_mask(target, mask, frame):
    require(not target.is_symlink() and not target.exists(), 'Resolve interrupted mask first')
    pending = target.with_suffix('.pending')
    with pending.open('xb') as f:
        np.savez_compressed(f, mask=mask, frame=frame)
    pending.replace(target)


def same_mask(a, b):
    with np.load(a, allow_pickle=False) as f, np.load(b, allow_pickle=False) as g:
        require(set(f.files)==set(g.files)=={'mask','frame'}, 'Unexpected mask archive')
        for k in ('mask','frame'):
            x,y=f[k],g[k]
            require(x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes(),
                    'Changed geometry or labels')


def check_record(folder, pair, method, anchor, other, other_rec):
    name = prior.key(*pair)
    rec = folder/(name+'.json')
    require(not rec.is_symlink(), 'Linked receipt')
    row=read(rec)
    require(row['name']==name and row['method']==method and row['anchor'] is anchor and
            type(row['accepted']) is bool, 'Unexpected rolling record')
    file=rec.with_suffix('.npz')
    require(not file.is_symlink(),'Linked mask')
    if row['accepted']:
        require(row['hash']==digest(file) and type(row['quality']) is bool, 'Changed output mask')
        shape=tuple(row['shape'])
        layout=anatomy._layout(shape)
        require(row['profile']==buffer.footprint(shape,*layout,len(anatomy._IDS)), 'Wrong storage sizes')
        require(anchor == (max(shape)<=320 and np.prod(shape)<=19_000_000), 'Mismatch at original cutoff')
    else:
        require(not anchor and not file.exists() and row.get('failure') in
                {'Unsupported display field','Unsupported nonempty volume','Rolling section exceeds original vote budget',
                 'Empty volume','Insufficient image contrast','No connected foreground','Empty final mask'},
                'Unexpected segmentation failure')
    if other is not None:
        require(other_rec['name']==name and other_rec['accepted'] is row['accepted'] and
                other_rec.get('quality')==row.get('quality'), 'Changed availability or quality')
        if row['accepted']:
            previous = other/file.name
            require(not previous.is_symlink() and digest(previous)==other_rec['hash'], 'Changed anchor or repeat')
            same_mask(file,previous)
        if not anchor:
            for k in ('shape','profile','failure'):
                require(row.get(k)==other_rec.get(k), 'Repeat measurement changed')
    return row


def calculate(src, meta, pair, folder, method, anchor):
    name=prior.key(*pair)
    x, matrix=prior.checked_input(src,meta,*pair)
    sizes=geometry.verify(matrix)
    require(x.ndim==3 and min(x.shape)>=64 and min(sizes)>=.4 and max(sizes)<=2 and
            np.isfinite(x).all(), 'Nonstandard original T1')
    aligned, frame=scan.display_grid(x,matrix)
    image=scan.as_byte(aligned)
    del aligned
    rec=dict(name=name,method=method,anchor=anchor)
    try:
        _, shape=buffer.box(image)
        rec['shape']=list(shape)
        require(anchor==(max(shape)<=320 and np.prod(shape)<=19_000_000),
                'Incorrect original exclusion')
        mask,profile=buffer.compute(image)
    except buffer.Limit as exc:
        require(not anchor, 'Regression on anchor')
        rec.update(accepted=False,failure=str(exc))
    else:
        native=scan.reslice(mask,frame,matrix,x.shape,0)
        try:
            geometry.qc(x,native,matrix)
            good=True
        except ValueError:
            good=False
        path=folder/(name+'.npz')
        save_mask(path,mask,frame)
        rec.update(accepted=True,quality=good,profile=profile,hash=digest(path))
    prior.lock(folder/(name+'.json'),rec)

def review(root, inputs, repeat=False, run=False):
    src, baseline, meta, rows, identity = inputs
    anchors, extra = selection(rows)
    base = directory(root/OUT)
    folder = directory(base/('repeat' if repeat else 'first'))
    comparison = baseline
    previous = {q:r for q,r in zip(prior.SCHEDULE,rows,strict=True)}
    first = None
    if repeat:
        comparison=base/'first'
        previous = review(root,inputs)
        first=digest(comparison/'complete.json')
    stamp=folder/'method.json'
    if run:
        description=dict(study=identity, first=first, execution=environment())
        prior.lock(stamp,description)
    else:
        description=read(stamp)
    require(not stamp.is_symlink() and description['study']==identity and description['first']==first and
            isinstance(description['execution'],str) and len(description['execution'])==64,
            'Mismatched procedure or execution')
    if repeat:
        require(description['execution']!=read(comparison/'method.json')['execution'],
                'A second local installation is required for repetition')
    method=digest(stamp)
    schedule=extra if repeat else anchors+extra
    hashes={}
    accepted={}
    for j,pair in enumerate(schedule,1):
        name=prior.key(*pair)
        rec=folder/(name+'.json')
        anchor=pair in anchors
        if run and not rec.exists():
            start=time.monotonic()
            require(not rec.is_symlink() and not (folder/'complete.json').exists(),
                    'Refuse to replace a missing locked record')
            calculate(src,meta,pair,folder,method,anchor)
            print('V6 · checked',j,'of',len(schedule),'·',round(time.monotonic()-start,1),'s',flush=True)
        accepted[pair]=check_record(folder,pair,method,anchor,comparison if anchor or repeat else None,
                                    previous[pair])
        hashes[name]=digest(rec)
    require({p.stem for p in folder.glob('*.npz')}==
            {r['name'] for r in accepted.values() if r['accepted']} and
            {p.stem for p in folder.glob('*.json')}-{'method','complete'}==set(hashes),
            'Wrong set of output masks')
    ending=dict(method=method,records=hashes)
    if run:
        require(source(root)[-1]==identity, 'Inputs changed during study')
        prior.lock(folder/'complete.json',ending)
    require(read(folder/'complete.json')==ending, 'Changed or incomplete study')
    return accepted


def run(root,repeat=False):
    review(root,source(root),repeat,True)
    print('V6 · verified all requested masks and exclusions')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--repeat',action='store_true')
    args=cli.parse_args()
    run(args.root,args.repeat)
