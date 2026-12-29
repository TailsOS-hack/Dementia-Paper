"""WHV-L11. Freeze combined validation rules before assessment, twice.

The V member predictions come directly from the corresponding L1 repetition.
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
                          temporal_cells as cells, temporal_input as inputs,
                          temporal_train as train)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


JOINT = {'Fine':'FullFine', 'Coarse':'FullCoarse'}
ARMS = ('FullFine', 'FullCoarse', 'V', 'Fine', 'Coarse')


def destinations(root,repeat):
    extra = '-repeat' if repeat else ''
    return root/(train.FOLDER+extra),root/(vtrain.FOLDER+extra)


def data_identity(root,out,previous):
    require(not out.is_symlink() and not previous.is_symlink()
            and (out,previous) in [destinations(root,b) for b in (False,True)],
            'Runs do not correspond')
    return dict(name='WHV-L11',plan=digest(inputs.PLAN),v=digest(previous/'lock.json'),
                models=digest(out/'complete.json'),input=digest(root/inputs.FOLDER/'index.json'),
                method=digest(Path(__file__)),training=digest(Path(train.__file__)),
                algorithm=digest(Path(base.__file__)),vtraining=digest(Path(vtrain.__file__)),
                calibration=digest(Path(base.numeric.__file__)),torch=str(torch.__version__),
                numpy=np.__version__)


def context(root,repeat):
    out,previous = destinations(root,repeat)
    signature = data_identity(root,out,previous)
    rows,x,package = inputs.verify(root)
    vlock,_,original,vraw = base.verify(root,previous)
    for r,o,entry in zip(rows,original,package['records'],strict=True):
        require(dict(r,accepted=o['accepted'])==o and r['accepted']==(entry['reason'] is None)
                and (not r['accepted'] or o['accepted']), 'Unmatched whole-volume input')
    proof = train.audit(root,out,rows)
    require(read(out/'complete.json')==proof,'Wrong model inventory')
    return out,signature,rows,x,proof,vlock,vraw


def members(out,proof,m,k):
    result=[]
    for s in train.SEEDS:
        name=train.key(m,k,s)
        result.append(train.load(out,name,proof['fits'][name]))
    return result


def combine(v,local):
    require(len(v)==3 and len(local)==3 and np.isfinite([*v,*local]).all(),
            'Missing whole-volume or local members')
    # Reuse V's original float32 member mean. Combine in double precision.
    return .5*base.value(v) + .5*(math.fsum(local)/3)


def compose(whole,regional):
    if not whole:
        require(not regional, 'No local evaluation after whole-volume failure')
        return {}
    require(len(whole)==3 and np.isfinite(whole).all(), 'Invalid V logit vector')
    item={'V':whole}
    if regional:
        require(set(regional)==set(cells.ARMS), 'Matched local branches required')
        for k in cells.ARMS:
            item[k]=[math.fsum(regional[k])/3]
            item[JOINT[k]]=[combine(whole,regional[k])]
    return item


@torch.no_grad()
def outputs(out,proof,rows,x):
    table=[{} for _ in rows]
    for mask in groups.SPLITS:
        if mask==groups.ALL:
            continue
        indices=set(groups.partition(rows,mask).tolist())
        eligible=[]
        for i,r in enumerate(rows):
            if not mask & groups.group_key(r['origin']['center']):
                require(i not in indices and r['i']==i, 'Training overlap')
                table[i][str(mask)]={}
                if r['accepted']:
                    eligible.append(i)
        require(eligible,'No local inputs in the excluded contributor group')
        for k in cells.ARMS:
            models=members(out,proof,mask,k)
            for i in eligible:
                a=torch.from_numpy(cells.representation(x[i],k)).unsqueeze(0)
                values=[m(a).item() for m in models]
                require(np.isfinite(values).all(), 'Invalid local prediction')
                table[i][str(mask)][k]=values
        print('L11 · completed predictions excluding groups for fit',mask,flush=True)
    return table


def calibrated(rows,raw,vraw,vlock):
    scores=[]
    for i,(row,regional,original) in enumerate(zip(rows,raw,vraw,strict=True)):
        bit=groups.group_key(row['origin']['center'])
        expected={str(m) for m in groups.SPLITS if not bit&m}
        require(i==row['i'] and set(regional)==set(original)==expected and len(expected)==3,
                'Incorrect out-of-group roles')
        result={}
        for key,terms in regional.items():
            require(set(terms)==(set(cells.ARMS) if row['accepted'] else set()),
                    'Matched local assessment denominator changed')
            result[key]=compose(original[key].get('V'),terms)
        scores.append(result)
    cuts={}
    for mask in base.CALIBRATE:
        pairs=base.composition(rows,mask)
        v=vlock['calibrations'][str(mask)]
        require(pairs==v['source'], 'Change to the original calibration folds')
        labels=[rows[i]['origin']['y'] for i,_ in pairs]
        rules={}
        for kind in ARMS:
            estimates=[scores[i][str(m)].get(kind) for i,m in pairs]
            rules[kind]=base.calibrate(labels,estimates)
        require(rules['V']==v['models']['V'],'Whole-brain calibration changed')
        cuts[str(mask)]=dict(mask=mask,source=pairs,models=rules)
    return scores,cuts


def seal(root,repeat):
    os.umask(0o077)
    out,method,rows,inputs_,proof,vlock,vraw=context(root,repeat)
    raw=outputs(out,proof,rows,inputs_)
    scores,cuts=calibrated(rows,raw,vraw,vlock)
    require(method==data_identity(root,*destinations(root,repeat)) and
            train.audit(root,out,rows)==proof,'Training changed during scoring')
    # Bind every prediction to its three actual local components.
    path=out/'omitted.json'
    capture.store(path,dict(local=raw,scores=scores))
    receipt=dict(method=method,outputs=digest(path),calibrations=cuts)
    capture.store(out/'lock.json',receipt)
    seal_path=out/'lock.sha256'
    require(not seal_path.is_symlink(),'Unexpected lock link')
    token=digest(out/'lock.json')+'\n'
    if not seal_path.exists():
        with seal_path.open('x') as f:
            f.write(token)
    require(seal_path.read_text()==token,'Incorrect lock receipt')
    print('L11 · frozen predictions, weights and calibration. No performance calculated.')


def verify(root,repeat):
    out,method,rows,x,proof,vlock,vraw=context(root,repeat)
    token=digest(out/'lock.json')
    require((root/(out.name+'-selection.sha256')).read_text().strip()==token==
            (out/'lock.sha256').read_text().strip(),'No matching selection receipt')
    lock=read(out/'lock.json')
    path=out/'omitted.json'
    require(lock['method']==method and digest(path)==lock['outputs'] and not path.is_symlink(),
            'Changed frozen results')
    raw=read(path)
    scores,cuts=calibrated(rows,raw['local'],vraw,vlock)
    require(raw['scores']==scores and cuts==lock['calibrations'],'Scoring or calibration drift')
    return lock,proof,rows,x,raw


def compare(root):
    a,b=[destinations(root,k)[0] for k in (False,True)]
    left,p,rows,arrays,raw=verify(root,False)
    right,q,other,second,repeat=verify(root,True)
    require(rows==other and all((x is None and y is None) or np.array_equal(x,y)
                                 for x,y in zip(arrays,second,strict=True)),
            'Different inputs for training repetition')
    require(p['method']==q['method'] and not (a/'omitted.json').samefile(b/'omitted.json'),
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
               locals_equal=raw['local']==repeat['local'],scores_equal=raw['scores']==repeat['scores'],
               cutoffs_equal=left['calibrations']==right['calibrations'],source=digest(Path(__file__)))
    capture.store(a/'repeated.json',proof)
    print('L11 · identical files',exact,'of',len(p['fits']), 'maximum difference',maximum)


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
