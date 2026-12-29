"""WHV-P6. Locked technical comparison on the complete retained MR-ART archive."""
from __future__ import annotations
from collections import Counter,defaultdict
import argparse
from pathlib import Path

import numpy as np

from cortex.study import (motion_head as head,motion_fit as train,motion_clinical as clinical,
                          motion_score,motion_report,motion_transfer,quality_holdout)
from cortex.study.cache import private
from cortex.study.motion_fetch import CONDITIONS
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


def metric(logit,probability,cut):
    """Input dimensions are draw, participant and [standard, instructed motion]."""
    x=np.asarray(logit,dtype='d')
    y=np.asarray(probability,dtype='d')
    require(x.ndim==3 and x.shape==y.shape and x.shape[2]==2 and x.shape[1]>=1 and
            np.isfinite(x).all() and np.isfinite(y).all() and np.all((y>=0)&(y<=1)) and
            0<=cut<=1,'Invalid technical comparison')
    denom=np.full(len(x),np.nan)
    sd=np.full(len(x),np.nan)
    if x.shape[1]>1:
        # Make a constant row exactly zero, including repeated non-binary fractions.
        denom=np.std(x[:,:,0]-x[:,0:1,0],axis=1,ddof=1)
        sd=np.std(y[:,:,0]-y[:,0:1,0],axis=1,ddof=1)
    movement=np.abs(x[:,:,1]-x[:,:,0]).mean(1)
    ratio=np.divide(movement,denom,out=np.full(len(x),np.nan),where=denom>0.)
    delta=y[:,:,1]-y[:,:,0]
    changed=(y[:,:,1]>=cut)!=(y[:,:,0]>=cut)
    return dict(ratio=ratio,logit_drift=movement,sd_logit=denom,sd_score=sd,
                absolute=np.abs(delta).mean(1),shift=delta.mean(1),flip=changed.mean(1))


def estimate(values):
    point=values[0]
    samples=values[1:]
    ok=samples[np.isfinite(samples)]
    sufficient=len(ok)*100>=95*len(samples)
    interval=(np.quantile(ok,[.025,.975]).tolist()
              if np.isfinite(point) and sufficient and len(ok)>1 else None)
    return dict(estimate=float(point) if np.isfinite(point) else None,ci=interval,
                valid=len(ok),undefined=len(samples)-len(ok))


def participants(records,condition):
    require(condition in CONDITIONS[1:],'Unknown motion condition')
    all_people=defaultdict(dict)
    for row in records:
        visits=all_people[row['participant']]
        name=row['condition']
        require(name in CONDITIONS and name not in visits,'Invalid or repeated acquisition')
        require(('failure' in row)!=('outputs' in row),'Missing input or contradictory failure')
        if 'outputs' in row:
            require(set(row['outputs'])==set(head.ARMS),'Missing arm')
            for pair in row['outputs'].values():
                require(len(pair)==2 and np.isfinite(pair).all() and 0<=pair[1]<=1,
                        'Invalid measurement')
        visits[name]=row
    pairs=[]
    events=Counter()
    for _,series in sorted(all_people.items()):
        require('standard' in series,'Missing standard acquisition')
        a=series['standard'].get('outputs')
        if condition not in series:
            events['no_acquisition']+=1
            continue
        b=series[condition].get('outputs')
        if a is None or b is None:
            events['missing_both' if a is None and b is None else
                   'missing_standard' if a is None else 'missing_motion']+=1
            continue
        pairs.append((a,b))
    require(len(pairs)+sum(events.values())==len(all_people),'Incorrect pairing')
    return pairs,dict(participants=len(all_people),paired=len(pairs),missing=dict(events))


def compare(records,cuts,condition,reps=10000):
    require(set(cuts)==set(head.ARMS) and all(0<=t<=1 for t in cuts.values()) and
            reps>=2,'Invalid thresholds or draws')
    pairs,out=participants(records,condition)
    n=len(pairs)
    out.update(models={},differences={},draws=reps)
    if n==0:
        return out
    rng=np.random.default_rng(622108+CONDITIONS.index(condition))
    index=np.vstack((np.arange(n),rng.integers(n,size=(reps,n))))
    raw={}
    for a in head.ARMS:
        values=np.asarray([(first[a],second[a]) for first,second in pairs],dtype='d')
        p=values[:,:,1]
        results=[]
        for start in range(0,reps+1,256):
            block=values[index[start:start+256]]
            results.append(metric(block[:,:,:,0],block[:,:,:,1],cuts[a]))
        raw[a]={key:np.concatenate([r[key] for r in results]) for key in results[0]}
        info={key:estimate(v) for key,v in raw[a].items()}
        high=p>=cuts[a]
        info.update(standard_above=int(high[:,0].sum()),motion_above=int(high[:,1].sum()),
                    changed=int(np.count_nonzero(high[:,0]!=high[:,1])),
                    standard_mean=float(p[:,0].mean()),motion_mean=float(p[:,1].mean()))
        out['models'][a]=info
    for new,old in clinical.PAIRS:
        out['differences'][new+'_'+old]={k:estimate(raw[new][k]-raw[old][k])
                                        for k in ('ratio','absolute','flip','shift')}
    return out


def priority(clinical_results,motion):
    levels=motion.get('differences',{}).get('R_Q',{}).get('ratio')
    valid=(levels is not None and levels['estimate'] is not None and
           levels['ci'] is not None and levels['valid']*100>=95*motion['draws'])
    criteria=clinical.decision_criteria(clinical_results['internal'])
    require(criteria==clinical_results['clinical_criteria'],'Clinical criteria changed')
    criteria.update(defined=valid,smaller_movement=bool(valid and levels['ci'][1]<0))
    return dict(criteria=criteria,recommend_fresh_test=all(criteria.values()))


def signature(root):
    return dict(code=digest(Path(__file__)),selection=digest(root/train.DIRECTORY/'lock.json'),
                comparison=digest(root/'motion-transfer/summary.json'),
                reference=digest(root/'motion-comparison/summary.json'),
                clinical=digest(root/train.DIRECTORY/'results/clinical.json'),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (head,train,clinical,motion_transfer,motion_report,motion_score,quality_holdout)})


def run(root):
    out=root/train.DIRECTORY/'results'
    private(out)
    lock=clinical.confirm(root)
    report=read(out/'clinical.json')
    meta=signature(root)
    require(all(report[k]==v for k,v in clinical.signature(root).items()) and
            report['records']==digest(out/'clinical-records.json'),'Clinical study changed')
    source=root/'motion-scores'
    idx=read(source/'index.json')
    prior=read(root/'motion-transfer/summary.json')
    require(prior['method']==motion_transfer.dependencies(root) and idx['method']==motion_score.signature(root)
            and len(idx['rows'])==436,'Run the unchanged R2 and R3 studies first')
    cases=[]
    for i,(row,item) in enumerate(zip(idx['rows'],quality_holdout.audit(root),strict=True)):
        earlier=read(root/'motion-transfer'/f'{i:03}.json')
        require(i==row['i']==earlier['i'] and row['digest']==item['digest']==earlier['origin']
                and earlier['condition']==item['condition'] and earlier['participant']==item['participant']
                and read(source/f'{i:03}.json')==row and row['explained']==('scores' in earlier),
                'Incorrect motion release linkage')
        case=dict(participant=item['participant'],condition=item['condition'])
        if row['explained']:
            x=motion_transfer.archive(source,row)
            z=head.terms(x).reshape(1,-1)
            result=case['outputs']={}
            for a,trained in lock['models'].items():
                raw,p,_,__=train.decision(trained,-1,z)
                result[a]=[float(raw[0]),float(p[0])]
        else:
            case['failure']=row['failure']
        cases.append(case)
    cuts={a:v['final']['threshold'] for a,v in lock['models'].items()}
    summary=dict(acquired=len(cases),matched=sum('outputs' in r for r in cases),
                 failures=dict(Counter(r['failure'] for r in cases if 'failure' in r)),cutoffs=cuts)
    for key in ('acquired','matched','failures'):
        require(summary[key]==prior['summary'][key],'Different technical coverage')
    for name in CONDITIONS[1:]:
        result=compare(cases,cuts,name)
        require(result['participants']==148 and all(result[k]==prior['summary'][name][k]
                for k in ('participants','paired','missing')),'Changed motion denominator')
        summary[name]=result
    summary['decision']=priority(report['summary'],summary['headmotion2'])
    require(signature(root)==meta and clinical.confirm(root)==lock,'Changed technical study')
    clinical.write_once(out/'motion-records.json',cases)
    clinical.write_once(out/'motion.json',dict(method=meta,records=digest(out/'motion-records.json'),summary=summary))
    print('Verified the common 436-acquisition denominator and computed both motion comparisons.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
