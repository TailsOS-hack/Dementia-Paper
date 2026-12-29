"""WHV-R2. Score every acquired MR-ART image regardless of reported grade.

This stage depends on the completed duplicate screen only, never QC scores.
Do not read any clinical or disease labels. Keep model outputs private.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from cortex import anatomy, geometry, scan, inference
from cortex.study import attribution as xi, harmony_prepare, quality_holdout
from cortex.study.cache import private, write_json
from cortex.study.freeze import verify_lock
from cortex.study.overlap import read
from cortex.study.prepare import require,digest


def signature(root):
    return dict(analysis='WHV-R2',lock=digest(root/'run/lock.json'),
                inventory=digest(root/'motion/inventory.json'),screen=digest(root/'quality/audit.json'),
                code=digest(Path(__file__)),atlas=anatomy.MODEL_DIGEST,
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (geometry,anatomy,scan,inference,harmony_prepare,xi,quality_holdout)})


def compute(path,net,cache):
    row = dict(accepted=False,scored=False,explained=False)
    try:
        raw,matrix = harmony_prepare.volume(path)
        structures,case = scan.analyze(raw,matrix)
        del structures,raw
    except ValueError as exc:
        row.update(failure=str(exc)[:200],stage='geometry')
        return row
    x,grid = case.features,case.projector.grid
    require(case.coverage['brain']==case.coverage['covered'],'Lost anatomical support')
    require(x.shape==(10,64,64,64) and np.allclose(grid[:3,:3],np.eye(3)*grid[0,0])
            and grid[0,0]>0,'Unsupported grid')
    row.update(accepted=True,coverage=case.coverage)
    try:
        ordinary,_ = net.predict(x)
        prob = float(ordinary[0])
        require(np.isfinite(prob) and 0<=prob<=1,'Invalid output')
    except ValueError as exc:
        row.update(failure=str(exc)[:200],stage='score')
        return row
    row.update(scored=True,p=prob)
    try:
        item = net.explain(x)
        error = max(item.error,abs(prob-item.probability))
        require(error<=inference.TOLERANCE and (prob>=net.threshold)==(item.probability>=net.threshold),
                'Explanation parity failed')
        mask = x[1]>.1
        row.update(parity=error,positive=item.display(mask,'AD') is not None,
                   decile=xi.top(item.signed[mask]) is not None)
    except ValueError as exc:
        row.update(failure=str(exc)[:200],stage='attribution')
        return row
    temp = cache.with_suffix('.tmp')
    with temp.open('wb') as f:
        # Preserve the other eight original channels for the separate R3 replay.
        # R2 reads signal, occupancy, spacing and the original signed map only.
        np.savez_compressed(f,signal=x[0],occ=x[1],signed=item.signed,step=grid[0,0],tissues=x[2:])
    temp.replace(cache)
    row.update(explained=True,archive=digest(cache))
    return row


def score(root,out):
    private(out)
    torch.set_num_threads(2)
    lock = verify_lock(root/'tensors',root/'run')
    require(lock['candidate']=='E','Incorrect selection')
    net = inference.Ensemble.load(root/'run/frozen/E.pt',lock['arms']['E']['sha256'])
    data = quality_holdout.audit(root)
    method = signature(root)
    if (out/'method.json').exists():
        require(read(out/'method.json')==method,'Technical scoring inputs changed')
    else:
        write_json(out/'method.json',method)
    rows = []
    for i,record in enumerate(data):
        begin = time.monotonic()
        path = root/'motion/images'/record['file']
        require(not path.is_symlink() and digest(path)==record['digest'],'T1 digest mismatch')
        entry,cache = out/f'{i:03}.json',out/f'{i:03}.npz'
        if not entry.exists():
            result = compute(path,net,cache)
            write_json(entry,dict(i=i,digest=record['digest'],**result))
        row = read(entry)
        require(row['digest']==record['digest'] and row['i']==i,'Unmatched image')
        require(not row['explained'] or digest(cache)==row['archive'],'Stale map array')
        rows.append(row)
        print(f'Motion · {i+1}/{len(data)} registered · {time.monotonic()-begin:.1f} s',flush=True)
    require(method==signature(root),'Scoring method changed')
    write_json(out/'index.json',dict(method=method,threshold=net.threshold,rows=rows))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    score(args.root,args.out)
