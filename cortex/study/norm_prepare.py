"""WHV-G1 anatomical reference from Basel alone. No classifiers or supervisory outcomes."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np

from cortex import anatomy,geometry,scan
from cortex.study import harmony_prepare,norm_audit
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

NAME = 'basel'
DIM = len(geometry.REGIONS)


def estimate(entries,table):
    """Cross-sectional age coefficient per decade, conditional on reported gender."""
    require(len(entries)==len(table)==len({r['participant'] for r in table}),'Reference pairing failed')
    design,outputs = [],[]
    for i,(s,t) in enumerate(zip(entries,table,strict=True)):
        require(s['source']==t['digest'] and s['index']==i and t['gender'] in ('male','female') and
                40<=t['age']<110,'Unexpected reference linkage')
        if not s['accepted']:
            continue
        outputs.append(s['fractions'])
        design.append([1.,(t['age']-60.)/10.,float(t['gender']=='male')])
    n = len(design)
    require(n>=70,'Insufficient reference coverage')
    X = np.asarray(design,dtype='d')
    Y = np.asarray(outputs,dtype='d')
    require((X[:,1]>=.5).sum()>=10 and set(X[:,2])=={0.,1.} and Y.shape==(n,DIM)
            and np.isfinite(X).all() and np.isfinite(Y).all() and
            np.all(Y>=0.) and np.all(Y.sum(1)<=1.00001),'Unexpected reference scope')
    params,_,rank,_ = np.linalg.lstsq(X,Y,rcond=None)
    require(rank==3 and np.isfinite(params).all(),'Rank deficient reference')
    return dict(n=n,channels=list(geometry.CHANNELS[2:]),decade=params[1].tolist(),
                design=['constant','age_decade','male_gender'],fit=params.tolist(),
                counts=dict(Counter('accepted' if r['accepted'] else r['failure'] for r in entries)),
                planes={k:sum(r['coverage'][k] for r in entries if r['accepted'])
                        for k in ('brain','acquired','covered')})


def signature(root):
    modules = (scan,geometry,anatomy,harmony_prepare,norm_audit)
    return dict(cohort=NAME,code=digest(Path(__file__)),atlas=anatomy.MODEL_DIGEST,
                audit=digest(root/'norm/audit.json'),release=digest(root/'norm'/NAME/'inventory.json'),
                dependencies={mod.__name__:digest(Path(mod.__file__)) for mod in modules})


def compute(path,entry):
    require(digest(path)==entry['digest'] and not path.is_symlink(),'Input image changed')
    if not entry['axes']:
        return dict(accepted=False,failure='Ambiguous release axes')
    try:
        raw,matrix = harmony_prepare.volume(path)
        image,case = scan.analyze(raw,matrix)
    except ValueError as e:
        return dict(accepted=False,failure=str(e)[:160])
    require(case.coverage['covered']==case.coverage['brain']>0 and
            case.coverage['acquired']==entry['planes'],'Incomplete reference coverage')
    x = case.features
    f = x[2:].sum((1,2,3),dtype='d')/x[1].sum(dtype='d')
    labels = image.original_labels
    counts = np.bincount(labels.ravel(),minlength=1+max(max(v) for v in geometry.REGIONS))
    fraction = np.array([counts[list(ids)].sum() for ids in geometry.REGIONS])/counts[1:].sum()
    require(np.allclose(f,fraction,atol=.000001,rtol=.000001),'Label integral changed')
    return dict(accepted=True,fractions=f.tolist(),coverage=case.coverage)


def build(root):
    dest = root/'norm/reference'
    private(dest)
    scans = norm_audit.validate(root,read(root/'norm/audit.json'))[NAME]
    folder,rows,_,_ = norm_audit.source(root,NAME)
    method = signature(root)
    records = []
    for i,(entry,row) in enumerate(zip(scans,rows,strict=True)):
        f = dest/f'{i:03}.json'
        header = dict(index=i,method=method,source=row['digest'])
        if not f.is_file():
            start = time.monotonic()
            result = compute(folder/'images'/row['file'],entry)
            write_json(f,dict(**header,**result))
            print(f'G1 Basel · {i+1}/{len(rows)} recorded · {time.monotonic()-start:.1f} s',flush=True)
        record = read(f)
        require(all(record[k]==v for k,v in header.items()),'Different acquisition or method')
        records.append(record)
    summary = estimate(records,rows)
    output = dict(method=method,summary=summary,scans=records)
    target = dest/'reference.json'
    if target.exists():
        require(read(target)==output,'Reference changed')
    else:
        write_json(target,output)
    checksum = target.with_suffix('.sha256')
    if not checksum.exists():
        checksum.write_text(digest(target)+'\n')
    verify(root)
    print(f"Sealed reference from {summary['n']}/{len(rows)} adults.",flush=True)


def verify(root):
    file = root/'norm/reference/reference.json'
    require(file.is_file() and digest(file)==file.with_suffix('.sha256').read_text().strip(),
            'Reference not sealed')
    record = read(file)
    require(record['method']==signature(root),'Stale preparation')
    _,rows,_,_ = norm_audit.source(root,NAME)
    require(estimate(record['scans'],rows)==record['summary'],'Inconsistent reference')
    return np.asarray(record['summary']['decade'],dtype='d')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    build(cli.parse_args().root)
