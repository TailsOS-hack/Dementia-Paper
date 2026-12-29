"""WHV-T2. Patient-independent projection of L1 development volumes only."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from cortex.study import (brainlat_prepare as prep, center_capture as native,
                          center_copies as copies, center_sampling as groups,
                          transformer_weights as source, transformer_volume as volume,
                          transformer_encoder as encoder)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


FOLDER='transformer-input'
WIDTH=encoder.FULL.width
PATCHES=encoder.FULL.tokens
CHANNELS=('First','Mean','Local','Random')
EXCLUSIONS=('insufficient landmark voxels','hemisphere order','head rotation',
            'landmark mismatch','expanded field required','missing local occupancy',
            'constant occupied signal')


def signature(root):
    checks={}
    for stage in ('raw','model'):
        path=root/copies.FOLDER/(stage+'.json')
        log=read(path)
        require(log['method']==copies.version(root,stage) and log['aggregate']['review']==0,
                'Resolve the development copy screen before T2')
        checks[stage]=digest(path)
    return dict(version='WHV-T2',plan=digest(volume.PLAN),copies=checks,
                input=digest(root/prep.INPUT/'index.json'),
                labels=digest(root/native.FOLDER/'index.json'),
                weights=digest(root/source.FOLDER/'index.json'),numpy=str(np.__version__),
                encoder=source.method(),program=digest(Path(__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in (prep,native,groups,copies,volume)})


def summarize(pretrained,random,weights):
    require(pretrained.shape==random.shape==(PATCHES,WIDTH) and
            random.dtype==pretrained.dtype==np.float32 and
            not np.array_equal(pretrained,random) and weights.shape==(PATCHES,) and
            weights.dtype==np.float64 and np.all(weights>=0) and
            abs(float(weights.sum())-1.)<1.e-12,
            'Mismatched contextual arrays')
    first=pretrained[0]
    whole=pretrained.mean(axis=0,dtype='d')
    local=np.einsum('pd,p->d',pretrained,weights,optimize=False)
    control=random.mean(axis=0,dtype='d')
    x=np.stack([first,whole,local,control])
    require(x.shape==(len(CHANNELS),WIDTH) and np.isfinite(x).all() and x.dtype==np.float64,
            'Invalid pooled block')
    return x


def key(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def encode(sample,models):
    require(set(models)==set(source.CONDITIONS),'Incomplete reference comparison')
    values={name:models[name].project(sample.image) for name in source.CONDITIONS}
    pooled=summarize(values['pretrained'],values['random'],sample.weights)
    return pooled,dict(image=key(sample.image),patches=key(sample.weights),
                       tokens={k:key(v) for k,v in values.items()},pooled=key(pooled))


def convert(root,row,fields,atlas,models):
    index=row['i']
    basic=dict(i=index,source=row['origin']['digest'])
    if not row['accepted']:
        require(fields is None,'Rejected scan has retained fields')
        return None,dict(**basic,accepted=False,stage='prior',failure=row['stage'])
    try:
        sample=volume.input_for(root,row,fields,atlas)
    except volume.Unsupported as issue:
        require(str(issue) in EXCLUSIONS,'Unplanned exclusion')
        return None,dict(**basic,accepted=False,stage='projection',failure=str(issue))
    pooled,hashes=encode(sample,models)
    return pooled,dict(**basic,accepted=True,hashes=hashes,properties=sample.properties)


def verify_record(row,item,path):
    require(row['i']==item['i'] and row['origin']['digest']==item['source'] and
            not path.is_symlink(),'Unexpected case mapping')
    if not item['accepted']:
        require(not path.exists() and 'hashes' not in item and 'properties' not in item and
                ((not row['accepted'] and item['stage']=='prior' and item['failure']==row['stage'])
                 or (row['accepted'] and item['stage']=='projection' and item['failure'] in EXCLUSIONS)),
                'Inconsistent technical exclusion')
        return None
    p=item['properties']
    require(row['accepted'] and p['axes']==row['brain_axes'] and
            0.<=p['angle']<=45.+1.e-9 and 0.<=p['rms']<=15. and
            1.<=p['expansion']<=1.5 and p['margin']>=2.-1.e-9 and
            0.<=p['error']<1.e-10 and 1<=p['local']<=p['patches']<=PATCHES,
            'Failed spatial checks')
    h=item['hashes']
    require(set(h)=={'tokens','image','patches','pooled'} and
            set(h['tokens'])==set(source.CONDITIONS) and
            len(set(h['tokens'].values()))==len(source.CONDITIONS) and
            all(prep.release.ident(x) for x in [h['image'],h['patches'],h['pooled'],*h['tokens'].values()]),
            'Missing hash or matched encoder control')
    require(path.is_file() and path.stat().st_size<40_000 and digest(path)==item['archive'],
            'Projection archive changed')
    with path.open('rb') as f:
        x=np.load(f,allow_pickle=False)
        require(f.read(1)==b'' and x.shape==(len(CHANNELS),WIDTH) and
                x.dtype==np.float64 and np.isfinite(x).all() and key(x)==h['pooled'],
                'Corrupt contextual summaries')
    return x


def save(path,x):
    pending=path.with_suffix('.pending')
    require(not pending.is_symlink() and not path.is_symlink(),'Unexpected representation file')
    if path.exists():
        require(path.stat().st_size<40_000 and np.array_equal(np.load(path,allow_pickle=False),x),
                'Existing projection differs after restart')
    else:
        with pending.open('wb') as f:
            np.save(f,x,allow_pickle=False)
        pending.replace(path)
    return digest(path)


def paths(folder,i):
    return folder/f'{i:03}.json',folder/f'{i:03}.npy'


def one(root,folder,row,fields,atlas,models,method,recheck):
    report,path=paths(folder,row['i'])
    require(not report.is_symlink() and not path.is_symlink(),'Unexpected case link')
    if recheck or not report.exists():
        pooled,item=convert(root,row,fields,atlas,models)
        if pooled is not None:
            if recheck:
                require(path.is_file() and digest(path)==read(report)['archive'],
                        'Missing primary projection')
            item.update(archive=save(path,pooled))
        item.update(method=method)
        if recheck:
            require(read(report)==item,'Independent reconstruction failed')
        else:
            native.store(report,item)
    item=read(report)
    require(item['method']==method,'Feature configuration changed')
    verify_record(row,item,path)
    return item


def ensure_complete(folder,rows,fields):
    require(len(rows)==len(fields)==prep.SIZE and
            {p.name for p in folder.glob('*.json')}=={f'{i:03}.json' for i in range(len(rows))} and
            {p.name for p in folder.glob('*.npy')}=={f"{r['i']:03}.npy" for r in fields if r['accepted']},
            'Incorrect projection counts')
    good=[a['hashes']['image'] for a in fields if a['accepted']]
    require(len(good)>0,'All projections failed. No T2 model can be estimated.')
    require(len(good)==len(set(good)),'Identical projected volumes require review')


def create(root,repeat=False):
    torch.set_num_threads(2)
    out=root/FOLDER
    folder=out/'features'
    private(folder)
    require(not out.is_symlink() and not folder.is_symlink(),'Unexpected feature directory')
    rows=prep.validate(root)
    fields=native.verify(root,rows)
    atlas=volume.reference()
    stage=signature(root)
    config=out/'method.json'
    log=out/'index.json'
    if repeat or log.exists():
        require(read(log)['method']==stage==read(config),'Unverified prior projection')
        require(all(paths(folder,i)[0].is_file() for i in range(len(rows))),'Missing receipt')
    native.store(config,stage)
    method=digest(config)
    models=source.load(root)
    allitems=[]
    for i,(row,labels) in enumerate(zip(rows,fields,strict=True)):
        start=time.monotonic()
        result=one(root,folder,row,labels,atlas,models,method,repeat)
        allitems.append(result)
        print('T2 · projection',f'{i+1}/{len(rows)} · {time.monotonic()-start:.1f} s',flush=True)
    ensure_complete(folder,rows,allitems)
    require(stage==signature(root),'Configuration changed during projection')
    native.store(log,dict(method=stage,channels=list(CHANNELS),fields=allitems))
    valid=sum(item['accepted'] for item in allitems)
    if repeat:
        native.store(out/'replayed.json',dict(input=digest(log),n=len(rows),available=valid,match=True))
    print('T2 · supported',valid,'of',len(rows),'records. Replay',repeat,flush=True)


def fetch(root):
    out=root/FOLDER
    folder=out/'features'
    rows=prep.validate(root)
    native.verify(root,rows)
    config=out/'method.json'
    log=out/'index.json'
    data=read(log)
    require(not out.is_symlink() and not folder.is_symlink() and
            data['method']==signature(root)==read(config) and data['channels']==list(CHANNELS),
            'Unverified feature inputs')
    items=data['fields']
    ensure_complete(folder,rows,items)
    method=digest(config)
    receipt=dict(input=digest(log),n=len(rows),available=sum(r['accepted'] for r in items),match=True)
    require(read(out/'replayed.json')==receipt,'Missing independent feature replay')
    features=[]
    records=[]
    for i,(row,item) in enumerate(zip(rows,items,strict=True)):
        p,f=paths(folder,i)
        require(item['method']==method and not p.is_symlink() and read(p)==item,
                'Feature receipt changed')
        features.append(verify_record(row,item,f))
        records.append({**row,'accepted':item['accepted']})
    return records,features


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--repeat',action='store_true')
    args=cli.parse_args()
    create(args.root,args.repeat)
