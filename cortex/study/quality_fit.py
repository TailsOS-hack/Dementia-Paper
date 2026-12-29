"""WHV-Q1 development only. Seal all quality models before testing.

Use the source grid for feature extraction. Reorientation is only used for
the duplicate screen. The held-out images are never opened by train().
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from cortex import quality
from cortex.study import motion_fetch, overlap, statistics
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

SEED = 771901
STUDY = 'WHV-Q1'
METHODS = {'full':list(range(len(quality.NAMES))), 'edge':[quality.REFERENCE]}


def partition(keys):
    people = sorted(set(keys))
    require(len(people)==148,'Participant roster changed')
    order = np.random.Generator(np.random.PCG64(SEED)).permutation(len(people))
    return {people[p]:(i%5 if i<100 else -1) for i,p in enumerate(order)}


def sources():
    return {Path(p).name:digest(Path(p)) for p in
            (__file__,quality.__file__,motion_fetch.__file__,overlap.__file__,statistics.__file__)}


def roster(root):
    rows, _ = motion_fetch.metadata(root/'motion')
    inv = read(root/'motion/inventory.json')
    require(inv['release']==motion_fetch.DOI and inv['tree']==motion_fetch.COMMIT,'Unverified release')
    require(len(rows)==len(inv['scans'])==436,'Missing image')
    fold = partition([r['participant'] for r in rows])
    for i,(r,q) in enumerate(zip(rows,inv['scans'],strict=True)):
        require(q['file']==f'{i:03}.nii.gz' and all(r[k]==q[k] for k in ('participant','condition')),
                'Acquisition linkage error')
        r.update(q,fold=fold[r['participant']])
    return rows


def prior(root):
    basis = root/'overlap/basis.json'
    complete = read(root/'overlap/complete.json')
    require(complete['basis']==digest(basis) and complete['release']==digest(root/'mind/inventory.json'),
            'Previous duplicate screen no longer applicable')
    keys = read(basis)['inputs']
    require(all(digest(root/k)==v for k,v in keys.items()),'Earlier cohort roster changed')
    records = [*read(basis)['entries'],complete['records']]
    return list(zip(records,[43,15,165,301,282],strict=True))


def fingerprints(records):
    return [(q['digest'],q['pixel']) for q in records],len(records)


def measure(path):
    im = nib.load(path)
    require(im.ndim==3, 'Expected a single structural volume')
    raw = np.ascontiguousarray(im.get_fdata(dtype=np.float32).T)
    require(np.isfinite(raw).all(),'Nonfinite source scan')
    orientation = nib.orientations.io_orientation(im.affine)
    conv = nib.orientations.ornt_transform(orientation,nib.orientations.axcodes2ornt(('R','A','S')))
    canonical = nib.orientations.apply_orientation(raw.T,conv)
    pixel = hashlib.sha256(np.ascontiguousarray(canonical.T)).hexdigest()
    spacing = list(map(float,im.header.get_zooms()[::-1]))
    try:
        features = quality.calculate(raw,spacing).tolist()
        failure = None
    except ValueError as error:
        features,failure = None,str(error)
    return dict(pixel=pixel,spacing=spacing,values=features,reason=failure)


def extract(rows,source,out):
    private(out)
    method = digest(Path(quality.__file__))+'|'+digest(Path(__file__))
    records = []
    for i,r in enumerate(rows):
        require(Path(r['file']).name==r['file'],'Unexpected path')
        path = source/'images'/r['file']
        require(not path.is_symlink() and path.stat().st_size==r['size'] and
                digest(path)==r['digest'],'Source verification failed')
        cache = out/(r['digest']+'.json')
        if not cache.exists():
            write_json(cache,dict(digest=r['digest'],method=method,**measure(path)))
        data = read(cache)
        require(data['method']==method and data['digest']==r['digest'],'Stale image features')
        records.append({**r,**data})
        if (i+1)%25==0 or (i+1)==len(rows):
            print(f'Image quality · {i+1}/{len(rows)} recorded',flush=True)
    return records


def ridge(x,y,columns):
    x,y = np.asarray(x,dtype='d'), statistics.labels(y)
    require(len(set(y))==2 and x.shape==(len(y),len(quality.NAMES)) and np.isfinite(x).all(),
            'Incomplete fit')
    z = x[:,columns]
    center = z.mean(0)
    scale = np.maximum(z.std(0),1e-8)
    design = np.c_[np.clip((z-center)/scale,-5,5),np.ones(len(z))]
    penalty = np.r_[np.full(len(columns),5.),.01]

    def objective(w):
        eta = np.einsum('ij,j->i',design,w)
        cost = np.sum(np.logaddexp(0.,eta)-y*eta)+.5*np.sum(penalty*w*w)
        grad = np.einsum('ij,i->j',design,expit(eta)-y)+penalty*w
        return cost,grad

    result = minimize(objective,np.zeros_like(penalty),method='L-BFGS-B',jac=True,
                      options=dict(maxiter=2000,ftol=1e-13,gtol=1e-8))
    require(result.success and np.isfinite(result.x).all() and np.max(np.abs(result.jac))<.001,
            'Quality fit failed convergence check')
    return dict(columns=columns,center=center.tolist(),scale=scale.tolist(),weights=result.x.tolist(),
                grad_max=float(np.max(np.abs(result.jac))))


def fit(records,columns):
    require(len(set(r['participant'] for r in records))==100,'Training roster error')
    f = np.array([r['fold'] for r in records])
    require(set(f)==set(range(5)),'Held-out row or missing fold')
    x = np.asarray([r['values'] if r['values'] is not None else
                    [np.nan]*len(quality.NAMES) for r in records])
    y = np.array([r['grade']==3 for r in records],int)
    valid = np.isfinite(x).all(axis=1)
    p = np.full(len(x),np.nan)
    for k in range(5):
        tr,va = (f!=k)&valid,(f==k)&valid
        require(not {r['participant'] for r,v in zip(records,tr) if v}.intersection(
                r['participant'] for r,v in zip(records,va) if v),'Fold leakage')
        model = ridge(x[tr],y[tr],columns)
        p[va] = quality.score(x[va],model)
    require(np.array_equal(valid,np.isfinite(p)),'Missing predictions')
    threshold = statistics.operating_point(y,p,.90)
    return dict(**ridge(x[valid],y[valid],columns),threshold=threshold,
                oof=[float(v) if np.isfinite(v) else None for v in p])


def verify(root):
    path = root/'quality/lock.json'
    require(digest(path)==(root/'quality/lock.sha256').read_text().strip(),'Broken quality seal')
    lock = read(path)
    require(lock['study']==STUDY and lock['seed']==SEED and lock['method']==sources() and
            lock['inventory']==digest(root/'motion/inventory.json') and
            lock['features']==digest(root/'quality/development.json') and
            lock['rows']==roster(root),'Quality study changed')
    return lock


def train(root):
    out = root/'quality'
    private(out)
    require(not (out/'lock.json').exists() and not (out/'lock.sha256').exists(),
            'Quality analysis already locked')
    method = sources()
    rows = roster(root)
    development = [r for r in rows if r['fold']>=0]
    records = extract(development,root/'motion',out/'measurements')
    checked = overlap.guard([*prior(root),fingerprints(records)])
    write_json(out/'development.json',records)
    print('Development acquisitions',len(records),'unmeasurable',
          sum(r['values'] is None for r in records),'including all earlier images',checked)
    models = {k:fit(records,v) for k,v in METHODS.items()}
    require(method==sources(),'Source changed during training')
    write_json(out/'lock.json',dict(study=STUDY,seed=SEED,method=method,rows=rows,
               inventory=digest(root/'motion/inventory.json'),features=digest(out/'development.json'),
               models=models))
    (out/'lock.sha256').write_text(digest(out/'lock.json')+'\n')
    verify(root)
    print('Frozen quality models verified',digest(out/'lock.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    train(parser.parse_args().root)
