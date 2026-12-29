"""WHV-L3. Frozen whole-volume profiles, fixed group splits and reciprocal calibration."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy

from cortex.study import (brainlat_prepare as prep,center_capture as cache,center_copies as copies,
                          center_lock as base,center_train as train,center_sampling as groups,
                          local_head as head,local_profiles as fields,numeric_audit,statistics)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


FOLDER='local-training'
COUNT=len(groups.SPLITS)*len(head.METHODS)


def version(root):
    receipts={}
    for stage in ('raw','model'):
        f=root/copies.FOLDER/(stage+'.json')
        data=read(f)
        require(data['method']==copies.version(root,stage) and data['aggregate']['review']==0,
                'Resolve the model input check before fitting')
        receipts[stage]=digest(f)
    return dict(name='WHV-L3',protocol=digest(fields.PLAN),copy_checks=receipts,
                roster=digest(root/prep.INPUT/'index.json'),features=list(fields.FEATURES),
                calibration=digest(train.DOC),source=digest(Path(__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (prep,train,groups,fields,head,cache,base,statistics,numeric_audit,copies)},
                libraries=dict(numpy=np.__version__,scipy=scipy.__version__))


def extract(root,rows):
    features=[]
    for i,row in enumerate(rows):
        entry=None
        if row['accepted']:
            entry=fields.profile(train.tensor(root,row))
            check=groups.shape_terms([row['ratios']])[0]
            require(np.max(np.abs(entry[:5]-check))<1.e-5,'Integrated masses disagree with segmentation')
        features.append(entry)
        if (i+1)%20==0:
            print('L3 · integrated',i+1,'of',len(rows),'records',flush=True)
    validate(rows,features)
    return features


def validate(rows,features):
    require(len(features)==len(rows)>0 and all(
            i==r['i'] and (v is not None)==r['accepted'] and
            (v is None or (v.shape==(fields.WIDTH,) and v.dtype==np.float64 and np.isfinite(v).all()))
            for i,(r,v) in enumerate(zip(rows,features,strict=True))),'Invalid profile roster')


def omitted(rows,features,models):
    validate(rows,features)
    require(set(models)==set(map(str,groups.SPLITS)),'Incomplete model table')
    raw=[{} for _ in rows]
    for mask in groups.SPLITS:
        k=str(mask)
        item=models[k]
        ids=groups.partition(rows,mask).tolist()
        require(item['indices']==ids and item['mask']==mask and
                set(item['models'])==set(head.METHODS),'Inconsistent training membership')
        if mask==groups.ALL:
            continue
        valid=[]
        for i,r in enumerate(rows):
            if (groups.group_key(r['origin']['center'])&mask)==0:
                require(i not in ids,'Unexpected training member among assessed group')
                raw[i][k]={}
                if r['accepted']:
                    valid.append(i)
        require(len(valid)>0,'No omitted record available')
        values=head.predict(np.stack([features[i] for i in valid]),item)
        for j,i in enumerate(valid):
            raw[i][k]={kind:[float(z[j])] for kind,z in values.items()}
    return raw


def calibrate(rows,raw):
    require(len(rows)==len(raw)>0,'Incomplete raw table')
    for i,(r,entries) in enumerate(zip(rows,raw,strict=True)):
        key=groups.group_key(r['origin']['center'])
        require(i==r['i'] and set(entries)=={str(p) for p in groups.SPLITS if not p&key},
                'Missing or in-sample output')
        for z in entries.values():
            require(set(z)==(set(head.METHODS) if r['accepted'] else set()) and
                    all(len(q)==1 and np.isfinite(q[0]) for q in z.values()),
                    'Wrong scoring denominator')
    cuts={}
    for mask in base.CALIBRATE:
        source=base.composition(rows,mask)
        labels=[rows[i]['origin']['y'] for i,_ in source]
        info={}
        for kind in head.METHODS:
            z=[raw[i][str(m)].get(kind) for i,m in source]
            info[kind]=base.calibrate(labels,z)
        cuts[str(mask)]=dict(mask=mask,source=source,models=info)
    return cuts


def train_all(rows,features):
    validate(rows,features)
    models={str(m):head.fit(rows,features,m) for m in groups.SPLITS}
    require(sum(len(v['models']) for v in models.values())==COUNT==28,'Incomplete fitted set')
    raw=omitted(rows,features,models)
    return dict(profiles=[None if v is None else v.tolist() for v in features],
                models=models,raw=raw,calibrations=calibrate(rows,raw))


def build(root):
    stamp=version(root)
    rows=prep.validate(root)
    result=train_all(rows,extract(root,rows))
    require(stamp==version(root),'Methods changed during fitting')
    return dict(method=stamp,**result)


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
    require(lock['method']==version(root),'Different model setup')
    return lock


def run(root,repeat):
    folder=root/FOLDER
    require(not folder.is_symlink(),'Unexpected model directory')
    private(folder)
    path=folder/'lock.json'
    if repeat:
        original=check(root,False)
        require(build(root)==original==check(root,False),'Independent L3 fit changed')
        cache.store(folder/'repeated.json',dict(lock=digest(path),identical=True,fits=COUNT))
        print('L3 reproduced all profiles, 28 fits, omitted outputs and cutoffs exactly.')
        return
    created=build(root)
    cache.store(path,created)
    f=path.with_suffix('.sha256')
    require(not f.is_symlink(),'Unexpected lock')
    if not f.exists():
        with f.open('x') as stream:
            stream.write(digest(path)+'\n')
    require(f.read_text().strip()==digest(path),'Existing lock differs')
    print('L3 sealed',COUNT,'models. SHA-256',digest(path),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--repeat',action='store_true')
    args=cli.parse_args()
    run(args.root,args.repeat)
