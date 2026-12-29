"""Reconstruct G1 and T1 age associations and T1 clinical stress tables.

Only read the checked releases, fitted-model metadata and calculated scores after
completion. Do not load images, train, alter thresholds or change model priority.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from math import isfinite
import json
import os
from pathlib import Path

import numpy as np

from cortex.study import clinical_check as paired

check = paired.verify
equal = paired.equal
HERE = Path(__file__).resolve().parent
AGE = ('E','F','G','H')
FROZEN = ('E','K','K0','L')
PAIRS = {'g1':('G_F','H_E','G_E'),'transfer':('K_K0','K_E','L_K','L_E')}
SAMPLES = {'temple':114,'hongkong':50}
REPS = 10000


def load(path):
    check(path.is_file() and not path.is_symlink())
    return paired.load(path)


def digest(path):
    check(path.is_file() and not path.is_symlink())
    return paired.digest(path)


def same(doc,expected):
    check(set(doc)==set(expected))
    for k,v in expected.items():
        equal(doc[k],v)


def rank_matrix(values,counts):
    """Centered doubled midranks, once for each example per bootstrap draw."""
    check(values.ndim==1 and len(values)==counts.shape[1] and counts.ndim==2
          and np.isfinite(values).all() and np.issubdtype(counts.dtype,np.integer)
          and np.all(counts>=0) and np.all(counts.sum(axis=1)==len(values)))
    _,code=np.unique(values,return_inverse=True)
    code=code.reshape(-1)
    offsets=np.arange(len(counts))[:,None]*len(values)
    bins=code+offsets
    histogram=np.bincount(bins.ravel(),weights=counts.ravel(),
                          minlength=counts.size).reshape(counts.shape)
    tied=2*np.cumsum(histogram,axis=1)-histogram-len(values)
    result=tied.ravel()[bins]
    check(np.all((counts*result).sum(axis=1)==0))
    return result


def blocks(age,scores,reps,seed):
    """Resample using frequencies, with paired draws across the methods."""
    n=len(age)
    rng=np.random.Generator(np.random.PCG64(seed))
    series={k:[] for k in scores}
    for start in range(0,reps,139):
        m=min(139,reps-start)
        index=rng.integers(n,size=(m,n))+n*np.arange(m)[:,None]
        freq=np.bincount(index.ravel(),minlength=m*n).reshape(m,n)
        if not start:
            freq=np.vstack((np.ones(n,dtype=int),freq))
        age_rank=rank_matrix(age,freq)
        mass=(freq*age_rank**2).sum(1)
        years=age-(freq*age).sum(1)[:,None]/n
        ss=(freq*years**2).sum(1)
        for key,score in scores.items():
            ranks=rank_matrix(score,freq)
            den=np.sqrt(mass*(freq*ranks**2).sum(1))
            num=(freq*ranks*age_rank).sum(1)
            r=np.divide(num,den,out=np.full(len(freq),np.nan),where=den>0)
            avg=(score*freq).sum(1)/n
            s=(freq*years*(score-avg[:,None])).sum(1)
            slope=np.divide(10*s,ss,out=np.full(len(freq),np.nan),where=ss>0)
            series[key].append(np.column_stack((r,slope,avg)))
    return {k:np.vstack(rows).T for k,rows in series.items()}


def interval(doc,array):
    check(np.ndim(array)==1 and len(array)>1 and not np.isinf(array).any())
    center=float(array[0]) if np.isfinite(array[0]) else None
    finite=sorted(array[1:][np.isfinite(array[1:])])
    endpoints=None
    if center is not None and len(finite)>=2:
        endpoints=[]
        for numerator in (1,39):
            i,b=divmod(numerator*(len(finite)-1),40)
            endpoints.append(float(((40-b)*finite[i]+b*finite[i+1])/40))
    same(doc,dict(estimate=center,valid_resamples=len(finite),ci=endpoints))
    return endpoints if len(finite)>=.95*(len(array)-1) else None


def verify_age(stage,rows,cuts,doc,seed,reps=REPS):
    check(stage in PAIRS and reps>=2)
    first=stage=='g1'
    names=AGE if first else FROZEN
    valid=[r for r in rows if r['accepted']]
    n=len(valid)
    check(set(cuts)==set(names) and all(isfinite(t) and 0<=t<=1 for t in cuts.values()))
    check(doc['accepted']==n and doc['eligible' if first else 'acquired']==len(rows))
    if first:
        check(doc['seed']==seed and doc['replicates']==reps)
        equal(doc['coverage'],n/len(rows))
        check(doc['failures']==dict(Counter(r['failure'] for r in rows if not r['accepted'])))
        check(doc['support']=={k:sum(r['coverage'][k] for r in valid)
                               for k in ('acquired','brain','covered')})
        check(doc['support']['brain']==doc['support']['covered'])
    else:
        check(doc['failed']==len(rows)-n)
    if n<2:
        check(not doc['estimable'] and doc['models']==doc['differences']=={})
        return
    age=np.array([r['age'] for r in valid],float)
    check(np.isfinite(age).all() and np.min(age)>=18)
    if first:
        same(doc['age'],dict(low=age.min(),high=age.max(),mean=age.mean()))
    check(all(set(r['scores'])==set(names) for r in valid) and
          set(doc['models'])==set(names) and set(doc['differences'])==set(PAIRS[stage]))
    x={k:np.array([r['scores'][k] for r in valid],float) for k in names}
    check(all(np.all((v>=0)&(v<=1)) for v in x.values()))
    states=blocks(age,x,reps,seed)
    for k,v in x.items():
        rho,slope,means=states[k]
        r=doc['models'][k]
        interval(r['spearman'],rho)
        interval(r['slope_decade'],slope)
        equal([r['minimum'],r['maximum'],r['sd']],[min(v),max(v),v.std(ddof=1)])
        npos=int(sum(z>=cuts[k] for z in v))
        if first:
            interval(r['mean'],means)
            check(r['cutoff']==cuts[k] and r['threshold_count']==npos)
            equal(r['threshold_fraction'],npos/n)
            equal(r['threshold_ci'],[paired.lower(npos,n),1-paired.lower(n-npos,n)])
        else:
            equal(r['mean'],float(means[0]))
            check(r['above']==npos)
    adequate=False
    for key,q in doc['differences'].items():
        a,b=key.split('_')
        delta=abs(states[a][0])-abs(states[b][0])
        bounds=interval(q['absolute_age'],delta)
        interval(q['signed_score'],states[a][2]-states[b][2])
        if key==('G_F' if first else 'K_E'):
            adequate=bool(n>=30 and bounds and min(np.ptp(x[a]),np.ptp(x[b]))>0)
    check(doc['estimable'] is adequate)


def exact_rates(d):
    def ba(r):
        check(r['ad']>0 and r['cn']>0)
        return (Fraction(r['tp'],r['ad'])+Fraction(r['tn'],r['cn']))/2
    return ba(d['clean']),sum(ba(d[k]) for k in paired.LEVELS[1:])/3


def criteria(stage,clinical,age,result):
    # Preserve the exact machine checks and compare ties using integer fractions.
    first=stage=='g1'
    new,ref=('G','F') if first else ('K','E')
    raw=clinical['arms']
    a,b=raw[new],raw[ref]
    ca,sa=exact_rates(a['views'])
    cb,sb=exact_rates(b['views'])
    key=new+'_'+ref
    d=clinical['differences'][key]
    equal([float(ca-cb),float(sa-sb)],[d['clean_balanced']['mean'],d['stressed_balanced']['mean']])
    covered=all(a['views'][k]['scored']>=b['views'][k]['scored'] for k in paired.LEVELS)
    both=all(a['views'][k]['tp']+a['views'][k]['fp']>0 and
             a['views'][k]['tn']+a['views'][k]['fn']>0 for k in paired.LEVELS)
    stable=bool(d['absolute']['mean'] is not None and d['absolute']['mean']<=0)
    if first:
        u,v=(m['views']['clean']['auroc'] for m in (a,b))
        tests=dict(lower_absolute_age=bool(age['estimable'] and
                    age['differences'][key]['absolute_age']['ci'][1]<0),
                    score_variability=bool(age['estimable'] and
                    age['models'][new]['sd']>=.8*age['models'][ref]['sd']>0),
                    clean_accuracy=d['clean_balanced']['mean']>=0,
                    stressed_accuracy=d['stressed_balanced']['mean']>=0,
                    coverage=covered,discrimination=u is not None and v is not None and u>=v-.02,
                    mean_absolute_drift=stable,both_classes=both)
        actual=result['recommend_fresh_test']
        exact=dict(tests,clean_accuracy=ca>=cb,stressed_accuracy=sa>=sb)
    else:
        bound=clinical['differences']['K_K0']['clean_balanced']['ci']
        tests=dict(positive_lower_bound=bool(bound and bound[0]>0),predicts_both=both,
                   clean=a['views']['clean']['balanced_accuracy']>=b['views']['clean']['balanced_accuracy'],
                   stressed=a['average']['balanced']['mean']>=b['average']['balanced']['mean'],
                   coverage=covered,drift=stable,
                   age=bool(age['estimable'] and age['differences'][key]['absolute_age']['estimate']<=0))
        actual=result['further_testing']
        exact=dict(tests,clean=ca>=cb,stressed=sa>=sb)
    check(tests==result['criteria'] and all(tests.values())==actual)
    return dict(as_recorded=actual,with_exact_counts=all(exact.values()),
                changes=sorted(k for k in tests if tests[k]!=exact[k]))


def runtime(root,name,target):
    folder=root/'runtime-equivalence'
    method=load(folder/name/'method.json')
    done=load(folder/name/'complete.json')
    check(method['stage']==name and method['method']==digest(HERE/'runtime_controls.py')
          and method['proof']==digest(folder/'verification.json')==
          (root/'runtime-verified.sha256').read_text().strip())
    check(done['method']==digest(folder/name/'method.json') and done['output']==digest(target)
          and done['checks'])
    for tag,h in done['checks'].items():
        check(len(tag)==11 and all(s.isdigit() and len(s)==3 for s in tag.split('x'))
              and len(tag.split('x'))==3)
        p=folder/name/'checks'/(tag+'.json')
        record=load(p)
        check(h==digest(p) and record['observed']==record['reference'])
    return len(done['checks'])


def checked_lock(root,name):
    check(name in ('transfer','p2','g1','run'))
    path=root/name/'lock.json'
    h=digest(path)
    check(h==path.with_suffix('.sha256').read_text().strip())
    if name!='run':
        check(h==(root/(name+'-selection.sha256')).read_text().strip())
    return load(path),h


def cutoffs(root,stage):
    check(stage in PAIRS)
    base,_=checked_lock(root,'run')
    check(base['candidate']=='E')
    cuts=dict(E=base['arms']['E']['calibration']['threshold'])
    study,h=checked_lock(root,stage)
    trained,_=checked_lock(root,'p2')
    check(study['roles']==trained['roles'])
    if stage=='g1':
        cuts['F']=trained['models']['F']['refit']['threshold']
        for k in 'GH':
            cuts[k]=study['models'][k]['refit']['threshold']
    else:
        for k in FROZEN[1:]:
            cuts[k]=study['models'][k]['final']['threshold']
    return cuts,h


def transferred(root,sample,n,hash_value):
    check(sample in ('temple','hongkong','stress'))
    folder=root/'transfer'/sample
    index=folder/'index.json'
    check(digest(index)==hash_value and load(index)['method']==load(folder/'method.json'))
    records=load(index)['records']
    check(len(records)==n)
    result=[]
    for i,h in enumerate(records):
        f=folder/f'{i:03}.json'
        check(digest(f)==h)
        row=load(f)
        check(row['row']==i and type(row['accepted']) is bool and
              row['accepted']==row['origin']['accepted'])
        if row['accepted']:
            check(set(row['scores'])==set(FROZEN) and row['scores']['E']==row['origin']['E']
                  and all(0<=z<=1 for z in row['scores'].values())
                  and row['coverage']['covered']==row['coverage']['brain']>0
                  and 0<=row['original_error']<=1.e-6 and 0<=row['mass_error']<=1.e-5)
        else:
            check('scores' not in row and row['origin']['E'] is None)
        result.append(row)
    return result


def confirm_support(rows,doc):
    ok=[q for q in rows if q['accepted']]
    expected=dict(acquired=len(rows),scored=len(ok),
                  planes={k:sum(v['coverage'][k] for v in ok) for k in ('brain','covered','acquired')},
                  max_error=max((v['original_error'] for v in ok),default=None),
                  mass_error=max((v['mass_error'] for v in ok),default=None))
    check(doc==expected and expected['planes']['covered']==expected['planes']['brain'])


def replay(root,name,g1_records,challenge=None):
    archive=root/'age-replay'/name
    record=archive/'manifest.json'
    source=load(record)
    check(source['original']==g1_records and source['spec']['cohort']==name and
          load(archive/'manifest-proof.json')==dict(digest=digest(record)))
    if challenge is None:
        return runtime(root,name,record)
    fields=source['fields']
    counts=dict(recomputed=0,reused=0,failed=0)
    check(0<len(fields)<=len(g1_records))
    for i,k in enumerate(sorted(fields)):
        check(len(k)==64 and all(c in '0123456789abcdef' for c in k))
        f=archive/'fields'/(k+'.json')
        item=load(f)
        check(digest(f)==fields[k] and item['input']==k)
        if item['rejection'] is None:
            check(digest(f.with_suffix('.npy'))==item['labels'])
            mode='recomputed' if i%10==0 else 'reused'
        else:
            check(item['labels'] is None and not f.with_suffix('.npy').exists())
            mode='failed'
        check(load(archive/'checks'/(k+'.json'))==dict(mode=mode,key=k,receipt=fields[k]))
        counts[mode]+=1
    check(load(archive/'replay.json')==dict(link=digest(record),challenge=challenge,
                                           eligible=len(g1_records),counts=counts))
    return counts


def technical(root,stage,report):
    technical_file=root/'g1/results/technical.json'
    g1=load(technical_file)
    check(digest(technical_file)==load(root/'g1/results/summary.json')['technical'])
    audit=load(root/'norm/audit.json')
    cuts,lock=cutoffs(root,stage)
    proof=digest(root/'g1/lock.json')
    check(g1['selection']==proof and report['selection' if stage=='g1' else 'lock']==lock)
    data=report['summary']['transfer' if stage=='g1' else 'technical']
    first=stage=='g1'
    records={}
    receipts={}
    for j,(name,n) in enumerate(SAMPLES.items()):
        roster=root/'norm'/name/'inventory.json'
        check(audit['method']['inventory'][name]==digest(roster))
        people=load(roster)['scans']
        rows=g1['records'][name]
        check(len(rows)==n==len({p['participant'] for p in people}) and
              n==len({p['digest'] for p in people}))
        challenge=None if first else report['challenges'][name]
        receipts[name]=replay(root,name,rows,challenge)
        tested=None if first else transferred(root,name,n,challenge)
        if tested is not None:
            confirm_support(tested,report['summary']['support'][name])
        selected=[]
        for i,(item,source,h) in enumerate(zip(people,audit['part'][name],rows,strict=True)):
            path=root/'g1'/name/f'{i:03}.json'
            original=load(path)
            check(digest(path)==h and original['lock']==proof and
                  original['index']==i and original['source']==item['digest']==source['digest']
                  and original['cohort']==name and original['age']==item['age']
                  and type(original['accepted']) is bool)
            if original['accepted']:
                c=original['coverage']
                check(0<=original['parity']<=1.e-6 and c['brain']==c['covered']>0 and
                      c['acquired']==source['planes'] and set(original['scores'])==set(AGE))
            else:
                check('scores' not in original and original['failure'])
            if first:
                selected.append(original)
            else:
                later=tested[i]
                orig=later['origin']
                check(orig['source']==item['digest'] and orig['age']==item['age'] and
                      orig['verified']==source and orig['i']==i and orig['condition']==name and
                      orig['role']==-1 and later['accepted']==original['accepted'] and
                      orig['E']==original.get('scores',{}).get('E'))
                if later['accepted']:
                    check(later['coverage']['brain']==original['coverage']['brain'])
                selected.append(dict(later,age=orig['age']))
        verify_age(stage,selected,cuts,data[name],416702+j if first else 416701)
        records[name]=selected
    primary='primary' if first else 'older'
    check(set(data)=={primary,*SAMPLES})
    subset=[v for v in records['temple'] if v['age']>=40]
    check(len(subset)==53)
    verify_age(stage,subset,cuts,data[primary],416701)
    return receipts


def stress(root,doc):
    group=load(root/'p2/results/records.json')
    g_report=load(root/'g1/results/clinical.json')
    ref,h=checked_lock(root,'transfer')
    prior=load(root/'transfer/results/clean.json')
    check(prior['lock']==doc['lock']==h and doc['clean']==digest(root/'transfer/results/clean.json')
          and prior['records']==digest(root/'transfer/results/clean-records.json') and
          doc['method']==digest(HERE/'transfer_report.py') and
          g_report['assessment']==digest(root/'p2/assessment/index.json'))
    frozen=load(root/'transfer/results/clean-records.json')
    roster=load(root/'tensors/index.json')['participants']
    check(len(roster)==43)
    rows=transferred(root,'stress',129,doc['challenges']['stress'])
    confirm_support(rows,doc['summary']['support']['stress'])
    accepted=load(root/'p2/assessment/index.json')['rows']
    check(len(accepted)==129)
    for rec,case in zip(rows,accepted,strict=True):
        orig=rec['origin']
        check(orig['verified']==case and case['source']==orig['source'] and
              case['view']==orig['condition'] and case['i']==orig['i'] and
              case['accepted']==orig['accepted'])
    slots={(r['origin']['i'],r['origin']['condition']):r for r in rows}
    check(len(slots)==129)
    size=0
    tables=0
    contrasts=0
    for stage,n,ad in [('train',32,21),('val',11,7)]:
        ids=[i for i,r in enumerate(roster) if r['split']==stage]
        y=[roster[i]['y'] for i in ids]
        check(len(ids)==n and sum(y)==ad and len(frozen[stage])==len(group[stage]['people'])==n)
        cuts={k:[] for k in FROZEN}
        people=[]
        for j,(i,b,c) in enumerate(zip(ids,group[stage]['people'],frozen[stage],strict=True)):
            role=ref['roles'][j] if stage=='train' else -1
            check(c['i']==i==b['i'] and role==b['role']==c['role'])
            clean=dict(E=b['clean']['E'],**c['scores'])
            check(set(clean)==set(FROZEN))
            person=dict(clean=clean)
            cuts['E'].append(group[stage]['thresholds']['E'][j])
            for key in FROZEN[1:]:
                item=ref['models'][key]
                params=item['final'] if role<0 else item['nested']['folds'][str(role)]['calibration']
                check(params['threshold']==c['thresholds'][key])
                cuts[key].append(params['threshold'])
            for cond in paired.LEVELS[1:]:
                r=slots.pop((i,cond))
                origin=r['origin']
                check(role==origin['role'] and r['accepted']==('E' in b[cond])
                      and origin['E']==b[cond].get('E'))
                person[cond]=r['scores'] if r['accepted'] else dict(failure=True)
            people.append(person)
        block=doc['summary'][stage]
        check(set(block['differences'])==set(PAIRS['transfer']))
        m,d=paired.paired(y,people,cuts,block)
        tables+=m
        contrasts+=d
        size+=4*n*len(FROZEN)
    check(not slots and size==688 and tables==32 and contrasts==40)
    return dict(positions=size,tables=tables,contrasts=contrasts)


def files(root,stage):
    folder=root/stage/'results'
    source=folder/'summary.json'
    check(stage in PAIRS and source.exists())
    info=dict(report=digest(source),code=digest(Path(__file__)),paired=digest(Path(paired.__file__)),
              roster=digest(root/'norm/audit.json'),age=digest(root/'g1/results/summary.json'),
              protocol=digest(HERE.parents[1]/'docs/whole-volume/technical-verification.md'))
    if stage=='transfer':
        path=root/'g1/results/recheck.json'
        check(load(path)['inputs']==files(root,'g1'))
        info.update(age_check=digest(path),clean=digest(root/'transfer/results/clean.json'),
                    participant_order=digest(root/'tensors/index.json'),
                    perturbations=digest(root/'p2/results/records.json'))
    return info


def run(root,stage):
    os.umask(0o077)
    check(root.is_dir() and not root.is_symlink() and stage in PAIRS and
          not root.resolve().is_relative_to(HERE.parents[1]))
    folder=root/stage/'results'
    stamp=files(root,stage)
    doc=load(folder/'summary.json')
    data=doc['summary']
    if stage=='g1':
        check(doc['clinical']==digest(folder/'clinical.json') and
              all(data[k]==v for k,v in load(folder/'clinical.json')['summary'].items())
              and data['transfer']==load(folder/'technical.json')['summary'])
        repetitions=None
        counts=paired.check(root,'g1')
        check(counts==(32,30))
        clinical=data['internal']
        main=data['transfer']['primary']
        comparisons=dict(tables=counts[0],contrasts=counts[1])
    else:
        repetitions=runtime(root,'stress',root/'transfer/stress/index.json')
        comparisons=stress(root,doc)
        clinical=data['train']
        main=data['technical']['older']
    receipts=technical(root,stage,doc)
    result=dict(inputs=stamp,stage=stage,technical_records=164,replay=receipts,
                priority=criteria(stage,clinical,main,data['decision']),
                clinical=comparisons,stress_runtime=repetitions)
    check(files(root,stage)==stamp)
    target=folder/'recheck.json'
    check(not target.is_symlink())
    if not target.exists():
        temp=target.with_suffix('.new')
        with temp.open('x') as stream:
            json.dump(result,stream,sort_keys=True,allow_nan=False,indent=2)
            stream.write('\n')
        temp.replace(target)
    check(load(target)==result)
    print(stage,'verified two technical cohorts and one nested subset.',comparisons)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('stage',choices=tuple(PAIRS))
    a=cli.parse_args()
    run(a.root,a.stage)
