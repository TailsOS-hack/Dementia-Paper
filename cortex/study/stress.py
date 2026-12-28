"""Prespecified WHV-X1 checks. This script cannot choose a model or change thresholds."""
from __future__ import annotations
import argparse
from copy import deepcopy
from itertools import combinations, islice
import json
from pathlib import Path
import time

import numpy as np
import torch
from cortex.inference import Ensemble
from cortex.networks import make_model
from cortex.study import attribution as xi
from cortex.study import statistics as stats
from cortex.study.cache import private, write_json
from cortex.study.fit import manifest,load_array
from cortex.study.freeze import verify_lock
from cortex.study.prepare import digest,require
from cortex.study.shuffled import load_control


def subset(x,net):
    return x if net.arm=='E' else x[:1]


def randomized(net,all_layers):
    torch.manual_seed(7391)
    models=[]
    for original in net.models:
        # Use identical random heads across the two controls.
        fresh=make_model(net.arm)
        result=fresh if all_layers else deepcopy(original)
        result.fc.load_state_dict(fresh.fc.state_dict())
        if net.arm=='E':
            result.centre.copy_(original.centre)
            result.spread.copy_(original.spread)
            result.regional.reset_parameters()
        models.append(result)
    return Ensemble(net.arm,models,dict(slope=net.slope,offset=net.offset,threshold=net.threshold),'randomized')


def stability(base,x,net,seed):
    out={}
    mask=x[1]>.1
    for name,moved,invert in xi.perturbations(x,seed):
        # A rigid transform is permitted only with a verified empty buffer.
        if name in ('rotation','translation'):
            margin=np.ones(mask.shape,bool)
            margin[1:-1,1:-1,1:-1]=False
            if np.any(moved[1][margin]>0):
                out[name]=dict(error='Motion left insufficient border')
                continue
        alt=net.explain(subset(moved,net))
        field=invert(alt.signed)
        common=mask&(invert(moved[1])>.1)
        stats=xi.agreement(base.signed,field,common)
        stats.update(score=alt.probability,absolute=abs(alt.probability-base.probability),
                     flip=alt.called_ad!=base.called_ad,parity=alt.error)
        out[name]=stats
    return out


def masked(x,ref,roi,only_intensity=False):
    alt=x.copy()
    if only_intensity:
        alt[0,roi]=ref[0,roi]
    else:
        alt[:,roi]=ref[:,roi]
    return alt


def deletion(x,net,base,blur,other,seed,reps=10):
    blocks=xi.Blocks(x,base.signed)
    signal=subset(x,net)
    rng=np.random.default_rng(seed)
    result={}
    for f in (.10,.05,.20):
        name=str(round(100*f))
        ids=blocks.highest(f)
        if ids is None:
            result[name]=dict(error='Insufficient positive blocks')
            continue
        matched=[blocks.control(ids,rng,low=True)]+[blocks.control(ids,rng) for _ in range(reps)]
        group=[ids]+[m for m,_ in matched]
        r=dict(blocks=len(ids),fraction=blocks.fraction(ids),low=matched[0][1],
               random={k:float(np.mean([d[k] for _,d in matched[1:]])) for k in matched[0][1]})
        interventions=[('blur',blur,False),('median',other,False)]
        if net.arm=='E':
            interventions.append(('intensity',blur,True))
        for method,ref,only_intensity in interventions:
            d=[]
            for i in range(0,len(group),4):
                batch=np.stack([masked(signal,subset(ref,net),blocks.mask(q),only_intensity)
                                for q in group[i:i+4]])
                d.extend((base.probability-net.predict(batch)[0].astype('d')).tolist())
            high,low,rand=d[0],d[1],float(np.mean(d[2:]))
            r[method]=dict(high=high,low=low,random=rand,vs_random=high-rand,vs_low=high-low)
        if net.arm=='D':
            r['intensity']=dict(r['blur'])
        result[name]=r
    return result


def occlusion(x,net,base,ref):
    """Independent local sensitivity from a sliding 8³ within-tissue median occluder."""
    mask=x[1]>.1
    signal=subset(x,net)
    alt=subset(ref,net)
    sweep=iter(xi.patches(mask))
    drops=[]
    means=[]
    density=np.zeros(mask.shape,dtype='d')
    count=np.zeros(mask.shape,dtype=int)
    while True:
        windows=list(islice(sweep,4))
        if not windows:
            break
        batch=np.repeat(signal[None],len(windows),axis=0)
        for arr,sl in zip(batch,windows):
            arr[(slice(None),)+sl]=alt[(slice(None),)+sl]
        delta=base.probability-net.predict(batch)[0].astype('d')
        for sl,drop in zip(windows,delta):
            density[sl]+=drop
            count[sl]+=1
            means.append(float(base.signed[sl][mask[sl]].mean()))
            drops.append(float(drop))
    ok=mask&(count>0)
    mean=density/np.maximum(count,1)
    return dict(windows=len(drops),fraction=float(ok.sum()/mask.sum()),
                window_rank=xi.signed_rank(np.asarray(means),np.asarray(drops)),
                **xi.agreement(base.signed,mean,ok))


def check_case(x,net,controls,i,reference):
    item=net.explain(subset(x,net))
    require(abs(item.probability-reference)<1e-6,'Validation replay differs')
    mask=x[1]>.1
    r=dict(score=item.probability,parity=item.error,
           mass=xi.mass_profile(item.signed,mask),
           predicted_mass=xi.mass_profile(item.signed if item.called_ad else -item.signed,mask))
    comp=[xi.agreement(a,b,mask) for a,b in combinations(item.components,2)]
    r['seeds']={k:xi.median([v[k] for v in comp]) for k in ('rank','dice')}
    r['seeds']['missing_dice_pairs']=sum(v['dice'] is None for v in comp)
    for name,model in controls.items():
        exp=model.explain(subset(x,model))
        r[name]=dict(**xi.agreement(item.signed,exp.signed,mask),score=exp.probability,
                     parity=exp.error)
    r['stability']=stability(item,x,net,11561+i)
    blur,other=xi.replacements(x)
    r['deletion']=deletion(x,net,item,blur,other,8566+i)
    r['occlusion']=occlusion(x,net,item,other)
    return r


def pool(rows,fields):
    return {k:xi.summary([r.get(k) for r in rows]) for k in fields}


def aggregate(rows,y,threshold):
    out=dict(n=len(rows),stability={},deletion={})
    for k in ('mass','predicted_mass','occlusion','seeds','head','random','shuffled'):
        out[k]=pool([r[k] for r in rows],rows[0][k])
    for k in ('head','random','shuffled'):
        out[k]['performance']=stats.evaluate(y,[r[k]['score'] for r in rows],threshold)
    for change in rows[0]['stability']:
        v=[r['stability'][change] for r in rows]
        result=pool(v,('absolute','flip','rank','dice','parity'))
        result['performance']=stats.evaluate(y,[z.get('score',np.nan) for z in v],threshold)
        out['stability'][change]=result
    for f in ('10','5','20'):
        local=[r['deletion'][f] for r in rows if 'error' not in r['deletion'][f]]
        res=dict(n=len(local),failed=len(rows)-len(local))
        if local:
            res.update(pool(local,('blocks','fraction')))
            for k in ('random','low','blur','median','intensity'):
                res[k]=pool([v[k] for v in local],local[0][k])
        out['deletion'][f]=res
    return out


def run_checks(source,run,report,permutation,out):
    private(out)
    torch.set_num_threads(4)
    lock=verify_lock(source,run)
    arm=lock['candidate']
    net=Ensemble.load(run/'frozen'/f'{arm}.pt',lock['arms'][arm]['sha256'])
    validation=json.loads((report/'validation.json').read_text())
    require(validation['lock']==digest(run/'lock.json'),'Wrong validation run')
    expected=validation['models'][arm]['probabilities']
    cases=[(i,row) for i,row in enumerate(manifest(source)) if row['split']=='val']
    require(len(cases)==len(expected)==11,'Wrong validation partition')
    controls={'head':randomized(net,False),'random':randomized(net,True),
              'shuffled':load_control(source,run,permutation)}
    record=dict(method=digest(Path(__file__)),metrics=digest(Path(xi.__file__)),
                permutation=digest(permutation/'permuted.json'),lock=validation['lock'],
                validation=digest(report/'validation.json'))
    status=out/'method.json'
    if status.exists():
        require(json.loads(status.read_text())==record,'Changed methods. Use a fresh output.')
    else:
        write_json(status,record)
    rows=[]
    for j,(i,row) in enumerate(cases):
        start=time.monotonic()
        target=out/f'case_{j:02}.json'
        with load_array(source,i,row) as arrays:
            x=arrays['x']
        if not target.exists():
            info=check_case(x,net,controls,j,expected[j])
            write_json(target,info)
        rows.append(json.loads(target.read_text()))
        print(f'Stress and attribution {j+1}/11 · {time.monotonic()-start:.1f} s',flush=True)
    y=np.array([row['y'] for _,row in cases])
    write_json(out/'summary.json',dict(version='WHV-X1',arm=arm,record=record,
                                       results=aggregate(rows,y,net.threshold)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('source','run','report','permutation','out'):
        cli.add_argument(k,type=Path)
    args=cli.parse_args()
    run_checks(args.source,args.run,args.report,args.permutation,args.out)
