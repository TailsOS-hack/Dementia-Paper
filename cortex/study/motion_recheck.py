"""Second calculation for the four prespecified volunteer motion comparisons.

Read only linked records of completed studies. No disease labels or other cohorts
are needed for these calculations. Keep every acquisition and failed comparison.
"""
from __future__ import annotations
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import exp, fsum, isclose, isfinite, tanh
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from cortex.study.cache import write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

LEVELS = ('standard', 'headmotion1', 'headmotion2')
ARMS = {'R3':'EFGHIJ', 'P5':'MO', 'P6':'PQR'}
DIFF = {'R3':('F_E','G_F','H_E','I_F','I_J'), 'P5':('O_M',), 'P6':('R_Q','Q_P','R_P')}
FILES = {'R2':'motion-comparison/summary', 'R3':'motion-transfer/summary',
         'P5':'slice-weighting/motion', 'P6':'motion-training/results/motion'}
DRAWS = 10000


def same(a, b):
    if isinstance(b, dict):
        require(isinstance(a,dict) and set(a)==set(b),'Different fields')
        for k,v in b.items():
            same(a[k],v)
    elif isinstance(b,(tuple,list)):
        require(isinstance(a,(tuple,list)) and len(a)==len(b),'Different lengths')
        for x,y in zip(a,b,strict=True):
            same(x,y)
    elif b is None or isinstance(b,(str,bool,int,np.integer)):
        require(a==b and ((type(a) is bool)==(type(b) is bool)),'Categorical mismatch')
    else:
        require(isinstance(a,(float,int,np.number)) and not isinstance(a,bool) and
                isfinite(a) and isfinite(b) and
                isclose(a,b,abs_tol=1.e-10,rel_tol=0.),'Numerical mismatch')


@lru_cache(maxsize=8)
def multiplicities(n,seed,reps):
    """Bootstrap weights without indexing outcome arrays by participant draws."""
    require(0<n<=148 and reps>1,'Invalid paired sample or number of draws')
    draw=np.random.Generator(np.random.PCG64(seed)).integers(n,size=(reps,n))
    table=np.bincount((draw+np.arange(reps)[:,None]*n).ravel(),minlength=reps*n)
    weights=np.vstack((np.ones(n,dtype=np.uint8),table.reshape(reps,n).astype(np.uint8)))
    require(np.all(weights.sum(1)==n),'Invalid resample')
    weights.setflags(write=False)
    return weights


def means(weights,x):
    return np.einsum('ij,j->i',weights,np.array(x,dtype=float))/weights.shape[1]


def limits(a):
    """Linear interpolation in the sorted finite draws."""
    sorted_values=sorted(a)
    def at(p):
        h=(len(a)-1)*p
        k=int(h)
        return float(sorted_values[k]+(h-k)*(sorted_values[k+1]-sorted_values[k]))
    return [at(.025),at(.975)]


def summary(values,reps=DRAWS):
    data=np.array([v for v in values if v is not None],dtype=float)
    require(np.isfinite(data).all(),'Nonfinite motion measurement')
    n=len(data)
    out=dict(n=n,missing=len(values)-n,mean=None,median=None,iqr=None,ci=None)
    if n:
        out.update(mean=fsum(data)/n,median=float(np.quantile(data,.5)),
                   iqr=np.percentile(data,[25,75]).tolist())
    if n>=2:
        out['ci']=limits(means(multiplicities(n,4816,reps),data)[1:])
    return out


def order(rows):
    people={}
    for row in rows:
        key=row['participant']
        by=people.setdefault(key,{})
        kind=row['condition']
        require(kind in LEVELS and kind not in by,'Duplicated or unknown condition')
        by[kind]=row
    require(all(LEVELS[0] in x for x in people.values()),'Missing standard')
    return dict(sorted(people.items()))


def decile(x):
    """Partition first, then resolve ties by original index."""
    k=int(np.ceil(.1*len(x)))
    if not k or not np.isfinite(x).all() or np.ptp(x)<=1.e-12:
        return None
    t=np.partition(x,len(x)-k)[-k]
    if t<=1.e-12:
        return None
    out=x>t
    out[np.flatnonzero(x==t)[:k-out.sum()]]=True
    return out


def agreement(first,second):
    require(first.shape==second.shape and first.ndim==1,'Invalid map comparison')
    rank=None
    if all(len(v) and np.isfinite(v).all() and np.ptp(v)>1.e-12 for v in (first,second)):
        a,b=[rankdata(x)-(len(x)+1)/2 for x in (first,second)]
        rank=float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)))
    m,n=decile(first),decile(second)
    dice=None if m is None or n is None else float(np.sum(m&n)/np.sum(m))
    return dict(rank=rank,dice=dice)


def point(first,second,t,measurement=None):
    ok=second is not None and second['scored']
    a=dict(acquired=second is not None,first=first['scored'],second=ok,paired=False,
           attempted=False,registered=False,rank=None,dice=None)
    if not (first['scored'] and ok):
        return a
    d=second['p']-first['p']
    sign=int(second['p']>=t)-int(first['p']>=t)
    a.update(signed=d,absolute=abs(d),flip=sign!=0,up=sign==1,down=sign==-1,paired=True)
    if first['explained'] and second['explained']:
        a.update(attempted=True)
        a.update(measurement(first,second))
    return a


def flow(items,t,reps):
    ok=[v for v in items if v['scored']]
    return dict(total=len(items),accepted=sum(r['accepted'] for r in items),
                scored=len(ok),explained=sum(r['explained'] for r in items),
                positive=sum(1 for r in items if r.get('positive')),
                decile=sum(1 for r in items if r.get('decile')),
                above=sum(1 for r in ok if r['p']>=t),
                failures=dict(Counter(r['failure'] for r in items if 'failure' in r)),
                score=summary([r['p'] for r in ok],reps) if
                len(set(r['participant'] for r in items))==len(items) else None)


def primary(rows,t,pairs,measurement,reps=DRAWS):
    people=order(rows)
    require(set(p['participant'] for p in pairs)==set(people) and len(pairs)==len(people)
            and 0<=t<=1,'Unmatched motion comparison')
    for r in rows:
        require(0<=r['explained']<=r['scored']<=r['accepted']<=1 and
                (not r['scored'] or 0<=r['p']<=1) and r['grade'] in (1,2,3),'Bad motion input')
    out=dict(total=len(rows),n=len(people),threshold=t,conditions={},grades={},
             parity=max((r['parity'] for r in rows if r['explained']),default=None),
             failures=dict(Counter(r['failure'] for r in rows if 'failure' in r)))
    for key in LEVELS:
        out['conditions'][key]=flow([r for r in rows if r['condition']==key],t,reps)
    for key in (1,2,3):
        out['grades'][str(key)]=flow([r for r in rows if r['grade']==key],t,reps)
    reconstructed=[]
    for pair,(who,visits) in zip(pairs,people.items(),strict=True):
        check={k:point(visits['standard'],visits.get(k),t,measurement) for k in LEVELS[1:]}
        same(pair,dict(participant=who,**check))
        reconstructed.append(check)
    for k in LEVELS[1:]:
        all_rows=[row[k] for row in reconstructed]
        a=[r for r in all_rows if r['acquired']]
        cells=Counter((r['first'],r['second']) for r in a)
        n=lambda col:sum(bool(r.get(col)) for r in a)
        result=dict(total=len(all_rows),acquired=len(a),missing=len(all_rows)-len(a),
                    scored=cells[True,True],standard_only=cells[True,False],
                    motion_only=cells[False,True],neither=cells[False,False],
                    flips=n('flip'),up=n('up'),down=n('down'),
                    registration_attempts=n('attempted'),registered=n('registered'),
                    map_failures=dict(Counter(r['failure'] for r in a if 'failure' in r)),
                    retention=summary([r['second'] for r in a if r['first']],reps),
                    coverage_change=summary([int(r['second'])-int(r['first']) for r in a],reps))
        for key in ('rank','dice','mask','signed','absolute','flip'):
            result[key]=summary([row.get(key) for row in all_rows],reps)
        out[k]=result
    complete=[r for r in reconstructed if all(v['acquired'] for v in r.values())]
    both=[r for r in complete if all(v['paired'] for v in r.values())]
    out['triplets']=dict(acquired=len(complete),paired=len(both),difference=summary([
        r['headmotion2']['absolute']-r['headmotion1']['absolute'] for r in both],reps))
    return out


def compare_scores(X,Y,t,method,reps):
    delta=Y-X
    flip=(Y>=t).astype(int)-(X>=t).astype(int)
    move=np.abs(delta)
    changes=np.abs(flip)
    info=dict(standard=summary(X,reps),signed=summary(delta,reps),absolute=summary(move,reps))
    before,after=int(np.count_nonzero(X>=t)),int(np.count_nonzero(Y>=t))
    if method=='P5':
        info.update(altered=summary(Y,reps),high_before=before,high_after=after,
                    changed=int(changes.sum()),flipped=summary(changes,reps))
    else:
        sd=(fsum((x-info['standard']['mean'])**2 for x in X)/(len(X)-1))**.5 if len(X)>1 else None
        info.update(motion=summary(Y,reps),above_standard=before,above_motion=after,
                    changes=int(changes.sum()),changes_down=int(sum(flip<0)),changes_up=int(sum(flip>0)),
                    sd_standard=sd,flip=summary(changes,reps))
    return info,dict(absolute=move,flip=changes)


def deviations(w,x):
    """Evaluate centered deviations around each draw's weighted mean."""
    if len(x)<2:
        return np.full(len(w),np.nan)
    shift=x-x.min()
    center=means(w,shift)
    var=(w*(shift[None,:]-center[:,None])**2).sum(1)/(len(x)-1)
    lo=np.min(np.where(w>0,x,np.inf),axis=1)
    hi=np.max(np.where(w>0,x,-np.inf),axis=1)
    var[lo==hi]=0.
    return np.sqrt(var)


def estimate(x):
    finite=x[1:][np.isfinite(x[1:])]
    valid=len(finite)
    defined=isfinite(x[0])
    ci=limits(finite) if defined and valid>1 and valid*20>=19*(len(x)-1) else None
    return dict(estimate=float(x[0]) if defined else None,ci=ci,valid=valid,undefined=len(x)-1-valid)


def penalty(logits,probs,t,w):
    raw,changed=logits.T
    x,y=probs.T
    flip=((x>=t)!=(y>=t))
    d=deviations(w,raw)
    move=means(w,np.abs(changed-raw))
    ratio=np.full(len(d),np.nan)
    active=d>0
    ratio[active]=move[active]/d[active]
    fields=dict(sd_logit=d,ratio=ratio,logit_drift=move,sd_score=deviations(w,x),
                flip=means(w,flip),shift=means(w,y-x),absolute=means(w,abs(y-x)))
    result={k:estimate(v) for k,v in fields.items()}
    result.update(standard_above=int(sum(x>=t)),motion_above=int(sum(y>=t)),
                  changed=int(sum(flip)),standard_mean=fsum(x)/len(x),motion_mean=fsum(y)/len(y))
    return result,fields


def supplemental(rows,cuts,condition,method,reps=DRAWS):
    require(method in ARMS and set(cuts)==set(ARMS[method]) and condition in LEVELS[1:]
            and all(0<=p<=1 for p in cuts.values()),'Unknown comparison')
    people=order(rows)
    field='outputs' if method=='P6' else 'scores'
    for row in rows:
        require((field in row)!=('failure' in row),'Missing or contradictory score')
        if field in row:
            require(set(row[field])==set(cuts),'Mismatched arms')
            for entry in row[field].values():
                if method=='P6':
                    require(len(entry)==2 and isfinite(entry[0]),'Invalid raw measurement')
                    entry=entry[1]
                require(0<=entry<=1,'Invalid score')
    missing=Counter()
    both=[]
    for group in people.values():
        std=group['standard']
        if condition not in group:
            missing['no_acquisition']+=1
            continue
        obs=group[condition]
        error=field not in std,field not in obs
        if any(error):
            name={(True,True):'both',(True,False):'standard',(False,True):'motion'}[error]
            missing[name+'_failed' if method=='P5' else 'missing_'+name]+=1
        else:
            both.append([std[field],obs[field]])
    n=len(both)
    results,work,contrasts={},{},{}
    if n:
        for k,t in cuts.items():
            pairs=np.array([[p[k],q[k]] for p,q in both],dtype=float)
            if method=='P6':
                w=multiplicities(n,622108+LEVELS.index(condition),reps)
                results[k],work[k]=penalty(pairs[:,:,0],pairs[:,:,1],t,w)
            else:
                results[k],work[k]=compare_scores(*pairs.T,t,method,reps)
        for label in DIFF[method]:
            a,b=label.split('_')
            if method=='P6':
                contrasts[label]={key:estimate(work[a][key]-work[b][key])
                                  for key in ('absolute','flip','shift','ratio')}
            else:
                contrasts[label]={key:summary(work[a][key]-work[b][key],reps)
                                  for key in ('absolute','flip')}
    base=dict(paired=n,missing=dict(missing))
    if method=='P5':
        d=contrasts.get('O_M',{})
        return dict(**base,people=len(people),models=results,change=d.get('absolute'),
                    flip_difference=d.get('flip'))
    base.update(participants=len(people),differences=contrasts)
    if method=='P6':
        return dict(**base,draws=reps,models=results)
    return dict(**base,estimates=results)


def scalar(array,model):
    """Independently read regional volumes and apply the saved linear predictor."""
    fit=model['fits']['final']
    cal=model['final']
    scale=float(np.sum(array[1],dtype='d'))
    require(scale>0,'No tissue')
    f=[float(array[j].sum(dtype='d'))/scale for j in (5,7,2,4,6)]
    z=[-f[0],-f[1],-f[2],f[3],f[4]/max(1.e-6,f[0]+f[4])]
    terms=[2*tanh((value-c)/(2*s))*w for value,c,s,w in
           zip(z,fit['centre'],fit['spread'],fit['coefficients'],strict=True)]
    raw=fit['intercept']+fsum(terms)
    adjusted=raw*cal['slope']+cal['offset']
    q=exp(-abs(adjusted))
    prob=(1 if adjusted>=0 else q)/(1+q)
    return raw,prob


def alignment(first,second):
    """Repeat the fixed transform. Check overlap, ranks and top decile separately."""
    from cortex.study import harmony_evaluate as r
    try:
        a=r.image(first['signal'],first['step'])
        b=r.image(second['signal'],second['step'])
        mapping=r.registration(a,b)
        pull=lambda field:r.pull(r.image(second[field],second['step']),a,mapping)
        left=first['occ']>.1
        right=pull('occ')>.1
        common=left&right
        dc=float(2*common.sum()/(left.sum()+right.sum())) if left.any() and right.any() else None
        if dc is None or dc<.85:
            return dict(mask=dc,failure='overlap')
        transformed=pull('signed')
    except (RuntimeError,ValueError):
        return dict(failure='registration')
    if not np.isfinite(transformed).all():
        return dict(mask=dc,failure='nonfinite')
    return dict(mask=dc,registered=True,**agreement(first['signed'][common],transformed[common]))


def loaded(path):
    require(path.is_file() and not path.is_symlink(),'Missing or redirected record')
    return read(path)


def inputs(root):
    from cortex.study import motion_score, quality_holdout, runtime_controls
    folder=root/'motion-scores'
    index=loaded(folder/'index.json')
    require(runtime_controls.verify(root,'motion')>0 and
            index['method']==motion_score.signature(root) and
            len(index['rows'])==436,'Unverified source')
    rows=[]
    for i,(r,q) in enumerate(zip(index['rows'],quality_holdout.audit(root),strict=True)):
        require(i==r['i'] and r['digest']==q['digest'] and
                loaded(folder/f'{i:03}.json')==r,'Mismatched acquisition')
        require(('failure' in r)!=r['explained'] and
                r['scored']==('p' in r) and r['explained']==('archive' in r),
                'Mismatched score status')
        rows.append(dict(**r,participant=q['participant'],condition=q['condition'],grade=q['grade']))
    require(len(order(rows))==148 and len({x['digest'] for x in rows})==436 and
            [sum(r['condition']==k for r in rows) for k in LEVELS]==[148,141,147],
            'Acquisition flow changed')
    return rows,index['threshold']


def arrays(root,row):
    path=root/'motion-scores'/f"{row['i']:03}.npz"
    require(not path.is_symlink() and digest(path)==row['archive'],'Changed motion archive')
    with np.load(path,allow_pickle=False) as a:
        x=np.vstack([a['signal'][None],a['occ'][None],a['tissues']])
        signed=a['signed']
        step=float(a['step'])
    require(x.shape==(10,64,64,64) and x.dtype==np.float32 and np.isfinite(x).all() and
            signed.shape==x.shape[1:] and np.isfinite(signed).all() and
            0<step<100,'Invalid archive')
    return x,dict(signal=x[0],occ=x[1],signed=signed,step=step)


def confirm_primary(root,rows,t,report):
    import SimpleITK as sitk
    from cortex import inference
    from cortex.study import freeze,motion_report,harmony_evaluate
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    same(report['method'],dict(code=digest(Path(motion_report.__file__)),
         input=digest(root/'motion-scores/index.json'),
         registration=digest(Path(harmony_evaluate.__file__)),sitk=sitk.Version_VersionString()))
    lock=freeze.verify_lock(root/'tensors',root/'run')
    net=inference.Ensemble.load(root/'run/frozen/E.pt',lock['arms']['E']['sha256'])
    require(report['version']=='WHV-R2' and t==net.threshold and
            lock['candidate']==net.arm=='E','Wrong frozen model')
    count=0
    for row in rows:
        if row['explained']:
            x,a=arrays(root,row)
            e=net.explain(x)
            support=x[1]>.1
            require(e.probability==row['p'] and e.called_ad==(row['p']>=t) and
                    np.array_equal(a['signed'],e.signed) and
                    row['positive']==(e.display(support,'AD') is not None) and
                    row['decile']==(decile(e.signed[support]) is not None) and
                    e.error==row['parity'],'Map or score replay changed')
            count+=1
            if count%50==0:
                print('R2 replay',count,'verified',flush=True)
    paired=loaded(root/'motion-comparison/pairs.json')
    observed=primary(rows,t,paired,lambda a,b:alignment(arrays(root,a)[1],arrays(root,b)[1]))
    same(report['summary'],observed)
    require(observed['triplets']['acquired']==140,'Triplet flow changed')
    return dict(repeated=count,registered=sum(observed[k]['registered'] for k in LEVELS[1:]),
                pairs=sum(observed[k]['scored'] for k in LEVELS[1:]))


def additional(root,mode,doc,rows):
    """Read saved cutoffs and models, without touching the held-out clinical groups."""
    from cortex.study import motion_clinical, motion_penalty, motion_transfer, norm_seal
    from cortex.study import slice_weight, weight_eval
    if mode=='R3':
        same(doc['method'],motion_transfer.dependencies(root))
        saved=[loaded(root/'motion-transfer'/f'{i:03}.json') for i in range(len(rows))]
        ref=norm_seal.models(root,(-1,),'g1')[2]
        ref.update(norm_seal.models(root,(-1,),'i1')[2])
        cuts={k:ref[k,-1].threshold for k in ARMS[mode]}
        def replay(x):
            return {a:float(ref[a,-1].predict(x)[0][0]) for a in cuts}
    elif mode=='P5':
        folder=root/'slice-weighting'
        file=folder/'motion-private.json'
        require(doc['selection']==digest(folder/'lock.json') and doc['method']==slice_weight.VERSION
                and doc['evidence']==digest(file) and doc['input']==digest(root/'motion-scores/index.json')
                and doc['clinical']==digest(folder/'clinical.json'),'Wrong attention inputs')
        saved=loaded(file)
        lock=slice_weight.check_receipt(root)
        models={k:weight_eval.load_pool(root,lock,k,-1) for k in ARMS[mode]}
        cuts={k:v[1]['threshold'] for k,v in models.items()}
        def replay(x):
            return {a:weight_eval.score(model,x,check=True)['p'] for a,model in models.items()}
    else:
        same(doc['method'],motion_penalty.signature(root))
        file=root/'motion-training/results/motion-records.json'
        require(doc['records']==digest(file),'Changed penalty records')
        saved=loaded(file)
        models=motion_clinical.confirm(root)['models']
        cuts={k:v['final']['threshold'] for k,v in models.items()}
        def replay(x):
            return {a:scalar(x,model) for a,model in models.items()}
    return saved,cuts,replay


def confirm_extra(root,rows,t,doc,mode):
    from cortex.study import weight_motion,motion_penalty
    saved,cuts,replay=additional(root,mode,doc,rows)
    require(set(cuts)==set(ARMS[mode]) and (mode!='R3' or cuts['E']==t),'Wrong model set')
    scores='outputs' if mode=='P6' else 'scores'
    errors=[]
    failures=Counter()
    usable=repeated=0
    for i,(source,item) in enumerate(zip(rows,saved,strict=True)):
        require(source['participant']==item['participant'] and source['condition']==item['condition']
                and source['explained']==(scores in item) and item.get('i',i)==i,'Motion link changed')
        if mode=='R3':
            require(item['origin']==source['digest'],'Record mismatch')
        if not source['explained']:
            require(source['failure']==item['failure'],'Failure changed')
            failures[item['failure']]+=1
            continue
        if mode=='R3':
            error=abs(item['scores']['E']-source['p'])
            require(error==item['error'] and error<=1.e-6 and
                    (item['scores']['E']>=t)==(source['p']>=t),'E mismatch')
            errors.append(error)
        if mode=='P6' or usable%10==0:
            values=replay(arrays(root,source)[0])
            same(item[scores],values)
            for key,threshold in cuts.items():
                value=lambda z:z[key][1] if mode=='P6' else z[key]
                require((value(values)>=threshold)==(value(item[scores])>=threshold),
                        'Decision mismatch')
            repeated+=1
        usable+=1
    out=dict(cutoffs=cuts,failures=dict(failures))
    if mode=='P5':
        out.update(n=len(saved),scored=usable)
    else:
        out.update(acquired=len(saved),matched=usable)
    for cond in LEVELS[1:]:
        out[cond]=supplemental(saved,cuts,cond,mode)
    if mode=='R3':
        out['max_replay']=max(errors,default=None)
    elif mode=='P5':
        clinical=loaded(root/'slice-weighting/clinical.json')['summary']['train']
        out['decision']=weight_motion.decision(clinical,out['headmotion2'])
    else:
        clinical=loaded(root/'motion-training/results/clinical.json')['summary']
        out['decision']=motion_penalty.priority(clinical,out['headmotion2'])
    same(doc['summary'],out)
    return dict(usable=usable,repeated=repeated,arms=len(cuts),
                pairs=sum(out[k]['paired'] for k in LEVELS[1:]))


def records_hash(root,mode):
    if mode=='R2':
        return digest(root/'motion-comparison/pairs.json')
    if mode=='R3':
        parts=[digest(root/'motion-transfer'/f'{i:03}.json') for i in range(436)]
        return sha256(''.join(parts).encode('ascii')).hexdigest()
    return digest(root/('slice-weighting/motion-private.json' if mode=='P5' else
                        'motion-training/results/motion-records.json'))


def run(root,mode):
    import torch
    torch.set_num_threads(4 if mode=='P5' else 2)
    path=root/(FILES[mode]+'.json')
    dst=path.with_name(path.stem+'-recheck.json')
    before=digest(path)
    roster=records_hash(root,mode)
    doc=loaded(path)
    rows,t=inputs(root)
    if mode=='R2':
        result=confirm_primary(root,rows,t,doc)
        proof=digest(root/'run/lock.json')
    else:
        proof=digest(root/'motion-comparison/summary-recheck.json')
        require(loaded(root/'motion-comparison/summary-recheck.json')['source']==
                digest(root/'motion-comparison/summary.json'),'Missing primary verification')
        result=confirm_extra(root,rows,t,doc,mode)
    receipt=dict(mode=mode,acquisitions=len(rows),participants=len(order(rows)),
                 source=before,input=digest(root/'motion-scores/index.json'),additional=proof,
                 code=digest(Path(__file__)),records=roster,draws=DRAWS,verified=result)
    require(digest(path)==before and inputs(root)==(rows,t) and
            roster==records_hash(root,mode),'Inputs changed during verification')
    if dst.exists():
        require(loaded(dst)==receipt,'Refusing to replace a different verification receipt')
    else:
        write_json(dst,receipt)
    print(mode,'verified',len(rows),'acquisitions,',DRAWS,'resamples and repeated model checks.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('mode',choices=tuple(FILES))
    args=parser.parse_args()
    os.umask(0o077)
    run(args.root,args.mode)
