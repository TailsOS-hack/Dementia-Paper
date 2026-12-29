"""WHV-L5. Compare labels on two grids with calibration on native inputs only."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy

from cortex.study import (brainlat_prepare as prep,center_capture as cache,center_copies as copies,
                          center_lock as base,center_train as train,center_sampling as groups,
                          center_space as fields,grid_shape as shape,grid_head as head,
                          local_head,numeric_audit,statistics)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


FOLDER='grid-training'
PLAN=Path(__file__).resolve().parents[2]/'docs'/'whole-volume'/'grid-study.md'
COUNT=len(groups.SPLITS)*len(head.METHODS)


def version(root):
    receipts={}
    for stage in ('raw','model'):
        f=root/copies.FOLDER/(stage+'.json')
        data=read(f)
        require(data['method']==copies.version(root,stage) and data['aggregate']['review']==0,
                'Resolve the input checks before measuring shape')
        receipts[stage]=digest(f)
    measure=root/fields.FOLDER/'comparison.json'
    require(read(measure)['version']==digest(measure.parent/'index.json'),'Changed L2 measurements')
    return dict(name='WHV-L5',protocol=digest(PLAN),copy_checks=receipts,
                roster=digest(root/prep.INPUT/'index.json'),measure=digest(measure),
                features=list(shape.FEATURES),calibration=digest(train.DOC),
                source=digest(Path(__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (prep,train,groups,shape,head,fields,cache,base,statistics,
                          numeric_audit,copies,local_head)},
                libraries=dict(numpy=np.__version__,scipy=scipy.__version__))


def subset(rows,failures):
    out=[]
    for i,(r,reason) in enumerate(zip(rows,failures,strict=True)):
        require(i==r['i'] and ((reason=='upstream' and not r['accepted']) or
                (r['accepted'] and reason in (None,'native','display','both'))),
                'Different grid study denominator')
        out.append(dict(r,accepted=reason is None))
    return out


def extract(root):
    rows,receipt,stamps=fields.verify(root)
    comparison=read(root/fields.FOLDER/'comparison.json')
    features,failures=[],[]
    for i,(row,stamp,check,reference) in enumerate(
            zip(rows,receipt,stamps,comparison['records'],strict=True)):
        source=fields.pair(root,row,stamp,check) if row['accepted'] else None
        x,failure=shape.paired(row,source,reference)
        features.append(x)
        failures.append(failure)
        del source
        if (i+1)%25==0:
            print('L5 · checked both grids',i+1,'of',len(rows),flush=True)
    require(fields.verify(root)==(rows,receipt,stamps),'Anatomical field changed')
    eligible=subset(rows,failures)
    validate(eligible,features)
    return eligible,features,failures


def validate(rows,features):
    require(len(features)==len(rows)>0 and all(
            i==r['i'] and (v is not None)==r['accepted'] and
            (v is None or (v.shape==(2,head.WIDTH) and v.dtype==np.float64 and
             np.isfinite(v).all() and (not fields.prior(r) or np.array_equal(v[0],v[1]))))
            for i,(r,v) in enumerate(zip(rows,features,strict=True))),'Invalid grid measurements')


def omitted(rows,features,models):
    validate(rows,features)
    require(set(models)==set(map(str,groups.SPLITS)),'Incomplete set of training groups')
    raw=[{} for _ in rows]
    for mask in groups.SPLITS:
        key=str(mask)
        item=models[key]
        ids=groups.partition(rows,mask).tolist()
        require(item['indices']==ids and item['mask']==mask and
                set(item['models'])==set(head.METHODS),'Inconsistent fitted groups')
        if mask==groups.ALL:
            continue
        valid=[]
        for i,r in enumerate(rows):
            if not groups.group_key(r['origin']['center'])&mask:
                require(i not in ids,'Training record among excluded centers')
                raw[i][key]={}
                if r['accepted']:
                    valid.append(i)
        require(valid,'No eligible record at an excluded center')
        values=head.predict(np.stack([features[i] for i in valid]),item)
        for j,i in enumerate(valid):
            raw[i][key]={kind:z[j].tolist() for kind,z in values.items()}
    return raw


def score(row,key,name,grid):
    require(grid in (0,1),'Unrecognized anatomical grid')
    pair=row[key].get(name)
    return [pair[grid]] if pair is not None else None


def calibrate(rows,raw):
    require(len(rows)==len(raw)>0,'Incomplete output table')
    for i,(r,entries) in enumerate(zip(rows,raw,strict=True)):
        key=groups.group_key(r['origin']['center'])
        require(i==r['i'] and set(entries)=={str(p) for p in groups.SPLITS if not p&key},
                'Missing or in-sample prediction')
        for z in entries.values():
            require(set(z)==(set(head.METHODS) if r['accepted'] else set()) and
                    all(len(q)==2 and np.isfinite(q).all() and
                        (not fields.prior(r) or q[0]==q[1]) for q in z.values()),
                    'Incorrect prediction denominator or projection')
    cuts={}
    for mask in base.CALIBRATE:
        source=base.composition(rows,mask)
        labels=[rows[i]['origin']['y'] for i,_ in source]
        info={}
        for kind in head.METHODS:
            native=[score(raw[i],str(m),kind,0) for i,m in source]
            info[kind]=base.calibrate(labels,native)
        cuts[str(mask)]=dict(mask=mask,source=source,models=info)
    return cuts


def train_all(rows,features):
    validate(rows,features)
    models={str(m):head.fit(rows,features,m) for m in groups.SPLITS}
    require(sum(len(v['models']) for v in models.values())==COUNT==21,'Incomplete fitted set')
    raw=omitted(rows,features,models)
    return dict(profiles=[None if v is None else v.tolist() for v in features],
                models=models,raw=raw,calibrations=calibrate(rows,raw))


def build(root):
    stamp=version(root)
    rows,features,failures=extract(root)
    result=train_all(rows,features)
    require(stamp==version(root),'Methods changed during fitting')
    return dict(method=stamp,failures=failures,**result)


def check(root,repeat=True):
    out=root/FOLDER
    path=out/'lock.json'
    proof=path.with_suffix('.sha256')
    receipt=root/(FOLDER+'-selection.sha256')
    require(all(not p.is_symlink() for p in (out,path,proof,receipt,out/'repeated.json')) and
            path.stat().st_size<10_000_000,'Invalid model archive')
    sha=digest(path)
    require(sha==proof.read_text().strip()==receipt.read_text().strip(),'Incorrect model lock')
    if repeat:
        require(read(out/'repeated.json')==dict(lock=sha,identical=True,fits=COUNT),
                'Missing clean checkout verification')
    lock=read(path)
    require(lock['method']==version(root),'Different analysis software or inputs')
    return lock


def run(root,repeat):
    folder=root/FOLDER
    require(not folder.is_symlink(),'Unexpected model directory')
    private(folder)
    path=folder/'lock.json'
    if repeat:
        original=check(root,False)
        require(build(root)==original==check(root,False),'Independent L5 fit changed')
        cache.store(folder/'repeated.json',dict(lock=digest(path),identical=True,fits=COUNT))
        print('L5 reproduced both grids, 21 fits, omitted results and decision rules exactly.')
        return
    created=build(root)
    cache.store(path,created)
    f=path.with_suffix('.sha256')
    require(not f.is_symlink(),'Unexpected lock')
    if not f.exists():
        with f.open('x') as stream:
            stream.write(digest(path)+'\n')
    require(f.read_text().strip()==digest(path),'Existing lock differs')
    print('L5 sealed',COUNT,'models. SHA-256',digest(path),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--repeat',action='store_true')
    args=cli.parse_args()
    run(args.root,args.repeat)
