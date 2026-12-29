"""WHV-T2. Seal training-only models, source omissions and decision rules."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy

from cortex.study import (transformer_input as data,transformer_head as head,
                          center_sampling as groups,center_lock as original,
                          center_capture as native,numeric_audit,statistics)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


FOLDER='transformer-training'


def version(root):
    return dict(experiment='WHV-T2',protocol=digest(data.volume.PLAN),
                inputs=digest(root/data.FOLDER/'index.json'),
                replay=digest(root/data.FOLDER/'replayed.json'),
                software=digest(Path(__file__)),numpy=str(np.__version__),scipy=scipy.__version__,
                dependencies={m.__name__:digest(Path(m.__file__)) for m in
                              (data,head,original,groups,numeric_audit,statistics,native)})


def inputs(records,features):
    require(len(records)==len(features)>0,'Incomplete inputs')
    for i,(r,t) in enumerate(zip(records,features,strict=True)):
        require(i==r['i'] and (t is not None)==r['accepted'],'Shifted or unexpected features')
        if t is not None:
            require(t.shape==(4,data.WIDTH) and t.dtype==np.float64 and np.isfinite(t).all(),
                    'Incorrect token summaries')


def fits(records,features):
    inputs(records,features)
    result={}
    for mask in groups.SPLITS:
        block={k:head.fit_one(records,features,mask,k) for k in head.ARMS}
        ids=groups.partition(records,mask)
        terms=groups.shape_terms([records[i]['ratios'] for i in ids])
        y,center,age=groups.parameters(records,ids)
        w=groups.weight(y,center,age,True)
        reference=groups.fit(terms,y,w,'J')
        values=block['Terms']['model']
        require(np.allclose(reference['coef'],values['coef'],atol=1.e-5,rtol=0.) and
                abs(reference['objective']-values['loss'])<1.e-8,
                'Independent regional control differs')
        for name,row in block.items():
            require(row['mask']==mask and row['indices']==ids.tolist()
                    and row['effective']==groups.effective(w) and row['model']['kind']==name,
                    'Fit does not belong to this partition')
        if mask in groups.OUTER:
            a,b=[block[k]['model'] for k in ('Joint','Stable')]
            require({**a,'kind':'Stable'}==b,'Stable differs without a group pair')
        result[str(mask)]=block
    require(sum(len(v) for v in result.values())==42,'Missing fits')
    return result


def predict(records,features,models):
    inputs(records,features)
    require(set(models)=={str(m) for m in groups.SPLITS},'Incomplete training table')
    raw=[{} for _ in records]
    for mask in groups.SPLITS:
        key=str(mask)
        block=models[key]
        train=groups.partition(records,mask).tolist()
        require(set(block)==set(head.ARMS),'Wrong methods')
        for item in block.values():
            require(item['indices']==train and item['mask']==mask,'Contaminated fit')
        if mask==groups.ALL:
            continue
        ids=[]
        for i,r in enumerate(records):
            if not groups.group_key(r['origin']['center'])&mask:
                require(i not in train,'In-sample prediction')
                raw[i][key]={}
                if r['accepted']:
                    ids.append(i)
        x=np.stack([features[i] for i in ids])
        u=groups.shape_terms([records[i]['ratios'] for i in ids])
        for arm in head.ARMS:
            model=block[arm]['model']
            require(arm==model['kind'],'Wrong prediction arm')
            logits=head.score(x,u,model)
            for i,z in zip(ids,logits,strict=True):
                raw[i][key][arm]=[float(z)]
    validate(records,raw)
    return raw


def validate(records,raw):
    require(len(records)==len(raw),'Omitted scores missing')
    for i,(r,scores) in enumerate(zip(records,raw,strict=True)):
        bit=groups.group_key(r['origin']['center'])
        require(i==r['i'] and len(scores)==3 and
                set(scores)=={str(k) for k in groups.SPLITS if not bit&k},
                'Wrong center assignment')
        for block in scores.values():
            require(set(block)==(set(head.ARMS) if r['accepted'] else set()) and
                    all(len(a)==1 and np.isfinite(a[0]) for a in block.values()),
                    'Incomplete contextual scores')


def calibrations(records,raw):
    validate(records,raw)
    result={}
    for mask in original.CALIBRATE:
        pairs=original.composition(records,mask)
        y=[records[i]['origin']['y'] for i,m in pairs]
        params={}
        for k in head.ARMS:
            logits=[raw[i][str(m)].get(k) for i,m in pairs]
            params[k]=original.calibrate(y,logits)
        result[str(mask)]=dict(mask=mask,source=pairs,models=params)
    return result


def compute(root):
    seed=version(root)
    records,features=data.fetch(root)
    table=fits(records,features)
    raw=predict(records,features,table)
    cuts=calibrations(records,raw)
    require(seed==version(root),'Methods changed during analysis')
    return dict(method=seed,models=table,raw=raw,calibrations=cuts)


def confirmed(root,replay=True):
    path=root/FOLDER
    file=path/'lock.json'
    receipt=root/(FOLDER+'-selection.sha256')
    require(not path.is_symlink() and not file.is_symlink() and not receipt.is_symlink() and
            file.stat().st_size<20_000_000,'Invalid model location')
    key=digest(file)
    require(receipt.read_text().strip()==key==file.with_suffix('.sha256').read_text().strip(),
            'Unverified T2 selection')
    bundle=read(file)
    require(bundle['method']==version(root),'Training design changed')
    if replay:
        require(read(path/'repeated.json')==dict(lock=key,identical=True,fits=42),
                'Independent fitting check missing')
    return bundle


def run(root,repeat):
    dest=root/FOLDER
    require(not dest.is_symlink(),'Unexpected training link')
    private(dest)
    if repeat:
        previous=confirmed(root,False)
        require(compute(root)==previous,'T2 models or calibration changed')
        native.store(dest/'repeated.json',dict(lock=digest(dest/'lock.json'),identical=True,fits=42))
        print('All 42 T2 fits, excluded-center scores and decision rules reproduced exactly.')
        return
    file=dest/'lock.json'
    items=compute(root)
    native.store(file,items)
    seal=file.with_suffix('.sha256')
    require(not seal.is_symlink(),'Unexpected training receipt')
    if not seal.exists():
        with seal.open('x') as f:
            f.write(digest(file)+'\n')
    require(seal.read_text().strip()==digest(file),'Training seal changed')
    print('T2 sealed 42 models with four sets of calibration rules.')
    print('T2 lock',digest(file))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--repeat',action='store_true')
    args=cli.parse_args()
    run(args.root,args.repeat)
