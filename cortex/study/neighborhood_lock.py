"""WHV-L13. Freeze matched validation rules before assessment, twice.

The J offset and E member predictions come from the corresponding L1 repetition.
Each person has exactly three source-excluded entries, including failures.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import math
import os

import numpy as np
import torch

from cortex.study import (center_capture as capture, center_lock as base,
                          center_sampling as groups, center_train as vtrain,
                          neighborhood as nets, neighborhood_input as inputs,
                          neighborhood_train as train)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


REFERENCES = ('J','E')
ARMS = (*nets.ARMS,*REFERENCES)


def destinations(root,repeat):
    extra = '-repeat' if repeat else ''
    return root/(train.FOLDER+extra),root/(vtrain.FOLDER+extra)


def data_identity(root,out,previous):
    require(not out.is_symlink() and not previous.is_symlink()
            and (out,previous) in [destinations(root,b) for b in (False,True)],
            'Runs do not correspond')
    return dict(name='WHV-L13',plan=digest(nets.PLAN),parent=digest(previous/'lock.json'),
                models=digest(out/'complete.json'),input=inputs.version(root),
                method=digest(Path(__file__)),training=digest(Path(train.__file__)),
                algorithm=digest(Path(base.__file__)),baseline=digest(Path(vtrain.__file__)),
                calibration=digest(Path(base.numeric.__file__)),torch=str(torch.__version__),
                numpy=np.__version__)


def context(root,repeat):
    out,previous = destinations(root,repeat)
    signature = data_identity(root,out,previous)
    rows,_,jraw,jlock = inputs.source(root,repeat)
    x,log = inputs.reduce_all(root,rows)
    require(log==read(out/'grids.json'), 'Different inputs than in fitting')
    proof = train.audit(root,out,rows)
    require(read(out/'complete.json')==proof,'Wrong model inventory')
    return out,signature,rows,x,proof,jlock,jraw


def members(out,proof,m,k):
    result=[]
    for s in train.SEEDS:
        name=train.key(m,k,s)
        result.append(train.load(out,name,proof['fits'][name]).double())
    return result


def combine(offset, adjustments):
    require(len(adjustments)==3 and np.isfinite([offset,*adjustments]).all(),
            'Missing seed corrections or baseline')
    total=float(offset)+math.fsum(adjustments)/3.
    require(math.isfinite(total),'Invalid logit')
    return total


def compose(original, corrections):
    if not corrections:
        require('J' not in original and 'E' not in original, 'Omitted a valid prediction')
        return {}
    require(set(corrections)==set(nets.ARMS) and len(original['J'])==1 and len(original['E'])==3
            and np.isfinite(original['E']).all(), 'Incorrect comparison arms')
    ref={k:original[k] for k in REFERENCES}
    return dict(ref,**{k:[combine(ref['J'][0],corrections[k])] for k in nets.ARMS})


def array(grid,arm):
    return torch.from_numpy(nets.features(grid,arm)).double()[None]


def weight(grid):
    return torch.from_numpy(nets.pools(grid)[0]).double()[None]


def corrections(models,x,p):
    require(len(models)==3 and len(x)==1, 'Expected three fits and one volume')
    scores=[m(x,p).item() for m in models]
    require(np.isfinite(scores).all(),'Invalid member estimate')
    return scores


@torch.no_grad()
def outputs(out,proof,rows,grids):
    """Compute moments once per scan. Apply only fits that omit its entire source."""
    banks={m:{k:members(out,proof,m,k) for k in nets.ARMS}
           for m in groups.SPLITS if m!=groups.ALL}
    owners={m:set(groups.partition(rows,m)) for m in banks}
    result=[]
    for i,(r,g) in enumerate(zip(rows,grids,strict=True)):
        bit=groups.group_key(r['origin']['center'])
        masks=[m for m in banks if not m&bit]
        require(i==r['i'] and len(masks)==3 and all(i not in owners[m] for m in masks)
                and (g is not None)==r['accepted'], 'Unexpected source roles')
        entry={str(m):{} for m in masks}
        if r['accepted']:
            p=weight(g)
            for k in nets.ARMS:
                x=array(g,k)
                for m in masks:
                    entry[str(m)][k]=corrections(banks[m][k],x,p)
        result.append(entry)
        if (i+1)%25==0:
            print('L13 · excluded-group grids',i+1,'of',len(rows),flush=True)
    return result


def calibrated(rows,raw,jraw,jlock):
    scores=[]
    for i,(row,regional,original) in enumerate(zip(rows,raw,jraw,strict=True)):
        bit=groups.group_key(row['origin']['center'])
        expected={str(m) for m in groups.SPLITS if not bit&m}
        require(i==row['i'] and set(regional)==set(original)==expected and len(expected)==3,
                'Incorrect out-of-group roles')
        result={}
        for key,terms in regional.items():
            require(set(terms)==(set(nets.ARMS) if row['accepted'] else set()),
                    'Matched spatial assessment denominator changed')
            result[key]=compose(original[key],terms)
        scores.append(result)
    cuts={}
    for mask in base.CALIBRATE:
        pairs=base.composition(rows,mask)
        v=jlock['calibrations'][str(mask)]
        require(pairs==v['source'], 'Change to the original calibration folds')
        labels=[rows[i]['origin']['y'] for i,_ in pairs]
        rules={}
        for kind in ARMS:
            estimates=[scores[i][str(m)].get(kind) for i,m in pairs]
            rules[kind]=base.calibrate(labels,estimates)
        require(all(rules[k]==v['models'][k] for k in REFERENCES),'Baseline calibration changed')
        cuts[str(mask)]=dict(mask=mask,source=pairs,models=rules)
    return scores,cuts


def seal(root,repeat):
    os.umask(0o077)
    out,method,rows,inputs_,proof,jlock,jraw=context(root,repeat)
    raw=outputs(out,proof,rows,inputs_)
    scores,cuts=calibrated(rows,raw,jraw,jlock)
    require(method==data_identity(root,*destinations(root,repeat)) and
            train.audit(root,out,rows)==proof,'Training changed during scoring')
    # Bind every prediction to its three actual correction terms.
    path=out/'omitted.json'
    capture.store(path,dict(corrections=raw,scores=scores))
    receipt=dict(method=method,outputs=digest(path),calibrations=cuts)
    capture.store(out/'lock.json',receipt)
    seal_path=out/'lock.sha256'
    require(not seal_path.is_symlink(),'Unexpected lock link')
    token=digest(out/'lock.json')+'\n'
    if not seal_path.exists():
        with seal_path.open('x') as f:
            f.write(token)
    require(seal_path.read_text()==token,'Incorrect lock receipt')
    print('L13 · frozen predictions, weights and calibration. No performance calculated.')


def verify(root,repeat):
    out,method,rows,x,proof,jlock,jraw=context(root,repeat)
    token=digest(out/'lock.json')
    require((root/(out.name+'-selection.sha256')).read_text().strip()==token==
            (out/'lock.sha256').read_text().strip(),'No matching selection receipt')
    lock=read(out/'lock.json')
    path=out/'omitted.json'
    require(lock['method']==method and digest(path)==lock['outputs'] and not path.is_symlink(),
            'Changed frozen results')
    raw=read(path)
    scores,cuts=calibrated(rows,raw['corrections'],jraw,jlock)
    require(raw['scores']==scores and cuts==lock['calibrations'],'Scoring or calibration drift')
    return lock,proof,rows,x,raw


def compare(root):
    a,b=[destinations(root,k)[0] for k in (False,True)]
    left,p,rows,arrays,raw=verify(root,False)
    right,q,other,second,repeat=verify(root,True)
    require(rows==other and all((x is None and y is None) or np.array_equal(x,y)
                                 for x,y in zip(arrays,second,strict=True)),
            'Different inputs for training repetition')
    require(p['method']==q['method'] and p['grids']==q['grids'] and not (a/'omitted.json').samefile(b/'omitted.json'),
            'Different training methods or same prediction file')
    exact=histories=epochs=0
    maximum=0.
    for name,f in p['fits'].items():
        g=q['fits'][name]
        for suffix in ('.pt','.json'):
            require(not (a/(name+suffix)).samefile(b/(name+suffix)), 'Repeated fit uses same file')
        log=read(a/(name+'.json'))
        rep=read(b/(name+'.json'))
        require(all(log[k]==rep[k] for k in ('draws','init','indices','mask','kind','seed','device')),
                'Different training assignment')
        exact+=int(f['weights']==g['weights'])
        histories+=int(log['history']==rep['history'])
        epochs+=sum(s==t for s,t in zip(log['history'],rep['history'],strict=True))
        u=train.load(a,name,f).state_dict()
        v=train.load(b,name,g).state_dict()
        maximum=max(maximum,max((u[k]-v[k]).abs().max().item() for k in u))
    proof=dict(locks=[digest(f/'lock.json') for f in (a,b)],n=len(p['fits']),exact=exact,
               epochs=epochs,histories=histories,maximum=maximum,
               corrections_equal=raw['corrections']==repeat['corrections'],scores_equal=raw['scores']==repeat['scores'],
               cutoffs_equal=left['calibrations']==right['calibrations'],source=digest(Path(__file__)))
    capture.store(a/'repeated.json',proof)
    print('L13 · identical files',exact,'of',len(p['fits']), 'maximum difference',maximum)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('task',choices=['seal','repeat','compare'])
    args=cli.parse_args()
    torch.set_num_threads(2)
    if args.task=='compare':
        compare(args.root)
    else:
        seal(args.root,args.task=='repeat')
