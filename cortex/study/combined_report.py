"""WHV-L7. Prespecified group comparisons with paired participant resampling."""
from __future__ import annotations
import argparse
from math import lcm
import os
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from cortex.study import (combined_training as train,combined_fit as fit,center_statistics as stats,
                          statistics as rates,center_capture,center_report as clinical)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import require,digest

CENTERS=train.CENTERS
ARMS=(*fit.MEMBERS,*fit.RULES)
PAIRS=(('Guarded','Equal'),('Guarded','Average'),('Average','Equal'),
       *(('Guarded',k) for k in fit.MEMBERS))
SEED=72501
RAW='raw'
CALIBRATED='threshold'


def denominator(cases):
    result=1
    require(set(cases)==set(CENTERS),'Missing development group')
    for group in CENTERS:
        y=rates.labels(cases[group]['y'])
        require(set(y)=={0,1} and len(y)<=281,'Unrecognized group denominator')
        result=lcm(result,2*int(y.sum()),2*(len(y)-int(y.sum())))
    require(result<2**48,'Oversized rate scale')
    return result


def classify(y,values,threshold,draws,scale):
    """Class rate numerators on a common integer scale, including failed cases."""
    y=rates.labels(y)
    p=np.asarray(values,dtype='d')
    draws=np.asarray(draws)
    valid=np.isfinite(p)
    require(not np.isinf(p).any() and y.shape==p.shape and np.isfinite(threshold) and
            draws.ndim==2 and len(draws)>1 and draws.shape[1]==len(y) and np.issubdtype(draws.dtype,np.integer) and
            np.all(draws[0]==1) and np.all(draws>=0),'Invalid class measurements')
    high=p>=threshold
    info=dict(n=len(y),scored=int(valid.sum()),cutoff=threshold,
              collapsed=np.unique(high[valid]).size<2)
    counts={}
    for label,key,metric in ((1,'ad','sensitivity'),(0,'cn','specificity')):
        group=y==label
        n=int(group.sum())
        require(n>0 and scale%(2*n)==0 and np.all(draws[:,group].sum(1)==n),
                'Unmatched class draws')
        mask=valid&group&(high==label)
        good=int(mask.sum())
        info[key]=n
        info['tp' if label else 'tn']=good
        info['fn' if label else 'fp']=int((group&valid).sum())-good
        info[key+'_failures']=int((group&~valid).sum())
        info[metric]=good/n
        info[metric+'_ci']=rates.exact(good,n)
        counts[metric]=draws[:,mask].sum(1,dtype=np.int64)*(scale//n)
    counts['balanced_accuracy']=(counts['sensitivity']+counts['specificity'])//2
    counts['least_class']=np.minimum(counts['sensitivity'],counts['specificity'])
    require(info['tp']+info['tn']+info['fp']+info['fn']==info['scored'],'Dropped failure')
    info['balanced_accuracy']=int(counts['balanced_accuracy'][0])/scale
    info['coverage']=info['scored']/len(y)
    info['least_class']=int(counts['least_class'][0])/scale
    return info,counts


def components(y,x,fitted,values):
    """Set one fitted contribution to zero with no redistribution of its weight."""
    good=np.isfinite(values)
    y=rates.labels(y)
    v,terms=fit.predict(fitted,x)
    require(len(y)==len(values) and np.array_equal(v,values[good]),'Unmatched reduced scores')
    full=values>=0.
    entries={}
    for j,k in enumerate(fit.MEMBERS):
        # Hold the intercept, feature definition, order and all other terms fixed.
        copy=terms.copy()
        copy[:,j]=0.
        test=copy.sum(1)+fitted['intercept']
        require(np.max(abs(v-terms[:,j]-test))<1.e-12,'Ablation mismatch')
        changed=full.copy()
        changed[good]=test>=0.
        result=dict(n=int(good.sum()),mean=float(terms[:,j].mean()),
                    absolute=float(abs(terms[:,j]).mean()),
                    switched=int((changed!=full).sum()),
                    up=int((changed&~full).sum()),down=int((full&~changed).sum()))
        for cls,measure in [(1,'sensitivity'),(0,'specificity')]:
            ids=(y==cls)&good
            before=int((y[ids]==full[ids]).sum())
            after=int((y[ids]==changed[ids]).sum())
            result[measure+'_change']=(after-before)/int((y==cls).sum())
        entries[k]=result
    return entries


def assemble(rows,run,profile,sets):
    parent,raw=run
    sources=clinical.assemble(rows,raw,parent['calibrations'])
    auxiliary=train.previous.assemble(rows,profile,sources)
    outputs={}
    for group in CENTERS:
        key=str(7^train.groups.group_key(group))
        spec=sets[key]
        g=sources[group]
        ids=g['ids']
        require(spec['mask']==int(key) and spec['source']==train.base.composition(rows,int(key)) and
                not set(ids)&{i for i,m in spec['source']},'Assessment group in training')
        entries={k:g['models'][k] for k in fit.MEMBERS if k!='Pair'}
        entries['Pair']=auxiliary[group]['models']['Pair']
        values=np.column_stack([entries[k]['raw'] for k in fit.MEMBERS])
        good=np.array([rows[i]['accepted'] for i in ids])
        require(np.all(np.isfinite(values)==good[:,None]) and np.any(good),
                'Misaligned combination')
        for i,index in enumerate(ids):
            check=train.vector(raw,profile['raw'],index,int(key),bool(good[i]))
            require((check is None and not good[i]) or
                    np.array_equal(values[i],check),'Different membership in model inputs')
        ablations={}
        for k in fit.RULES:
            recipe=spec['models'][k]
            model=recipe['fit']
            require(model['rule']==k,'Inconsistent fitted rule')
            v,_=fit.predict(model,values[good])
            predicted=[None]*len(ids)
            for j,value in zip(np.flatnonzero(good),v,strict=True):
                predicted[j]=[float(value)]
            entries[k]=clinical.decode(predicted,recipe['calibration'])
            ablations[k]=components(g['y'],values[good],model,entries[k]['raw'])
        outputs[group]=dict(ids=ids,y=g['y'],age=g['age'],models=entries,components=ablations)
    return outputs


def group_estimates(cases,draws,scale):
    """Keep the continuous ranking and both policies distinct."""
    y=cases['y']
    require(set(cases['models'])==set(ARMS),'Missing model')
    counts={RAW:{},CALIBRATED:{}}
    scores={}
    detail={}
    for k,r in cases['models'].items():
        raw,p=stats.probabilities(r)
        good=np.isfinite(raw)
        rated=np.isfinite(p)
        require(np.array_equal(good,np.isfinite(cases['models']['B']['raw'])) and
                (r['threshold'] is None or np.array_equal(rated,good)),
                'Mismatched acquisition set')
        fields=stats.score_details(y,r)
        auc,_=stats.pair_ranks(y,raw,cases['age'],draws)
        brier=stats.ratio(stats.weighted(draws,np.where(rated,(p-y)**2,0.)),stats.weighted(draws,rated))
        scores[k]=dict(auroc=auc,brier=brier,coverage=stats.weighted(draws,good)/len(y))
        item=dict(scores=fields,raw_rank=float(auc[0]),calibrated=int(rated.sum()),
                  rounding_crossings=int(np.sum(good&((raw>=0)!=(expit(raw)>=.5)))))
        require(abs(auc[0]-rates.auc(y[good],raw[good]))<=1.e-12,'Different raw rank')
        item[RAW],counts[RAW][k]=classify(y,raw,0.,draws,scale)
        if r['threshold'] is None:
            item[CALIBRATED]=counts[CALIBRATED][k]=None
        else:
            item[CALIBRATED],counts[CALIBRATED][k]=classify(y,p,r['threshold'],draws,scale)
        detail[k]=item
    return counts,scores,detail


def tables(matrix,divisor):
    numeric={key:{field:v/divisor for field,v in r.items()} for key,r in matrix.items()}
    out=stats.summarize(numeric,PAIRS)
    # Subtract integer counts before dividing for all paired rate differences.
    for a,b in PAIRS:
        if a in matrix and b in matrix:
            out['contrasts'][a+'-'+b]={k:stats.summary((v-matrix[b][k])/divisor)
                                        for k,v in matrix[a].items()}
    return out


def aggregate(cases,reps=stats.REPS):
    scale=denominator(cases)
    out={}
    pooled={RAW:{},CALIBRATED:{}}
    continuous={}
    votes={}
    for i,k in enumerate(CENTERS):
        c=cases[k]
        draws=stats.counts(c['y'],SEED+i,reps)
        groups,scores,detail=group_estimates(c,draws,scale)
        out[k]=dict(detail=detail,scores=stats.summarize(scores,PAIRS),
                    components=c['components'],policies={})
        continuous[k]=scores
        for rule in pooled:
            by_name={arm:v for arm,v in groups[rule].items() if v is not None}
            pooled[rule][k]=by_name
            out[k]['policies'][rule]=tables(by_name,scale) if by_name else None
    overall={}
    for rule,parts in pooled.items():
        results={}
        for arm in ARMS:
            if any(arm not in parts[group] for group in CENTERS):
                continue
            z=[parts[g][arm] for g in CENTERS]
            bas=np.stack([v['balanced_accuracy'] for v in z],axis=0)
            classes=np.stack([v['least_class'] for v in z],axis=0)
            # Each aggregate uses a common denominator for all arms and draws.
            results[arm]=dict(lowest_group=3*bas.min(0),mean_group=bas.sum(0),
                              lowest_class=3*classes.min(0))
            if rule==RAW:
                votes[arm]={field:int(v[0]) for field,v in results[arm].items()}
        overall[rule]=tables(results,3*scale) if results else None
    require(set(votes)==set(ARMS),'Unscored raw model')
    focus=overall[RAW]['contrasts']['Guarded-Equal']['lowest_group']
    criteria=dict(
        lower_positive=focus['ci'] is not None and focus['ci'][0]>0.,
        mean_at_least_all=all(votes['Guarded']['mean_group']>=v['mean_group'] for v in votes.values()),
        weakest_class_at_least_all=all(votes['Guarded']['lowest_class']>=v['lowest_class']
                                       for v in votes.values()),
        no_collapse=all(not out[g]['detail']['Guarded'][RAW]['collapsed'] for g in CENTERS),
        coverage=all(out[g]['detail']['Guarded'][RAW]['scored']==v[RAW]['scored']
                     for g in CENTERS for v in out[g]['detail'].values()))
    return dict(groups=out,overall=overall,
                continuous=stats.summarize(stats.average(continuous,CENTERS),PAIRS),
                paired_draws=reps,criterion=criteria,primary=focus)


def check_parents(group_results,prior,other):
    """Verify all five parent decisions at the original operating point."""
    for k in CENTERS:
        for arm in fit.MEMBERS:
            source=other if arm=='Pair' else prior
            expected=source[k]['detail'][arm]
            actual=group_results['groups'][k]['detail'][arm]
            require(actual['scores']==expected['scores'] and actual['calibrated']==expected['calibrated']
                    and actual[RAW]['scored']==expected['raw_scored'],'Changed scores or coverage')
            ref=expected['threshold']
            entry=actual[CALIBRATED]
            require((entry is None)==(ref is None),'Threshold availability changed')
            if ref is not None:
                require(entry['cutoff']==ref['threshold'] and
                        all(ref[j]==entry[j] for j in
                            ('n','scored','ad','cn','ad_failures','cn_failures','tp','tn','fp','fn')),
                        'Earlier decisions changed')


def run(root):
    torch.set_num_threads(2)
    key=root/train.FOLDER/'lock.json'
    doc,rows,runs,profile=train.confirm(root)
    inputs=dict(lock=digest(key),reps=stats.REPS,code=digest(Path(__file__)),
                stats=digest(Path(stats.__file__)),metrics=digest(Path(rates.__file__)))
    result={}
    for k in train.RUNS:
        cases=assemble(rows,runs[k],profile,doc['training'][k])
        result[k]=aggregate(cases)
    check_parents(result['initial'],read(root/clinical.train.FOLDER/'results/clinical.json')['results'],
                  read(root/train.local.FOLDER/'results/clinical.json')['results'])
    equal=result['initial']==result['repetition']
    require((runs['initial'][1]!=runs['repetition'][1] or equal)
            and inputs['lock']==digest(key) and train.signature(root)==doc['method'],
            'Mismatch on identical inputs or changed method')
    decision=all(all(r['criterion'].values()) for r in result.values())
    folder=root/train.FOLDER
    require(not folder.is_symlink(),'Unexpected output folder')
    private(folder)
    center_capture.store(folder/'summary.json',dict(method=inputs,summary=result['initial'],
                repeat=None if equal else result['repetition'],repeat_equal=equal,priority=decision))
    print('Compared three combinations and five controls with 281 development records.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    os.umask(0o077)
    run(cli.parse_args().root)
