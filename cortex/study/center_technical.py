"""WHV-L1. Independent technical repeats of newly fitted ensembles.

One participant contributes one summary regardless of the number of acquisitions.
No disease assumptions or performance estimates are derived for volunteers.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from cortex import inference
from cortex.study import (center_experiments as ex,center_lock as lock,center_train as train,
                          center_sampling as scheme,center_statistics as stat,freeze,
                          harmony_evaluate,motion_transfer,reference_fields as original)
from cortex.study.cache import private
from cortex.study.motion_fetch import CONDITIONS
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


KINDS=ex.KINDS
SOURCES=('harmony','motion')
FEATURES=('raw_ref','raw_alt','score_ref','score_alt','drift','raw_drift','signed',
          'raw_signed','flip','high_ref','high_alt')


def safe_mean(v):
    values=list(v)
    return None if not values or any(x is None for x in values) else float(np.mean(values))


def observation(pairs):
    """A reference and a comparison set, e.g., standard and altered motion."""
    require(len(pairs)>0,'Empty pair selection')
    for left,right in pairs:
        for s in (left,right):
            require(set(s)=={'p','call','raw'} and np.isfinite(s['raw']) and
                    (s['p'] is None or (np.isfinite(s['p']) and 0<=s['p']<=1)) and
                    (s['call'] is None or type(s['call'])==bool and s['p'] is not None),
                    'Invalid comparison score')
    def mean(name,j):
        return safe_mean(pair[j][name] for pair in pairs)

    def distance(name,absolute=True):
        values=[]
        for a,b in pairs:
            l,r=a[name],b[name]
            if None in (l,r):
                return None
            d=int(l!=r) if name=='call' else r-l
            values.append(abs(d) if absolute else d)
        return safe_mean(values)

    return dict(raw_ref=mean('raw',0),raw_alt=mean('raw',1),
                score_ref=mean('p',0),score_alt=mean('p',1),drift=distance('p'),
                raw_drift=distance('raw'),signed=distance('p',False),
                raw_signed=distance('raw',False),flip=distance('call'),
                high_ref=mean('call',0),high_alt=mean('call',1))


def prepare_comparison(z,visits):
    """Average the same list of paired acquisitions for both models."""
    require(visits and all(l!=r and z[l] is not None and z[r] is not None for l,r in visits),
            'Unpaired acquisition')
    return {arm:observation([(z[l][arm],z[r][arm]) for l,r in visits]) for arm in KINDS}


def validate_scores(records):
    for item in records:
        z=item.get('scores')
        require(z is None or set(z)==set(KINDS),'Unmatched technical predictions')


def scanner_pairs(records,groups,within=False):
    """Use run one on each scanner, or six ordered repeats on one scanner."""
    validate_scores(records)
    observed=[]
    lost=Counter()
    valid_pairs=0
    candidates=0
    included=set()
    for person,ids in sorted(groups.items()):
        require(len(set(ids))==len(ids)==6 and not included.intersection(ids) and
                all(records[i]['person']==person for i in ids),'Unlinked scanner repeats')
        included.update(ids)
        if within:
            require([records[i]['run'] for i in ids]==[1,2,3,4,5,6] and
                    len({records[i]['scanner'] for i in ids})==1,'Missing run or changed scanner')
        else:
            require({records[i]['run'] for i in ids}=={1} and
                    len({records[i]['scanner'] for i in ids})==6,'Different scanner set')
            ids=sorted(ids,key=lambda i:records[i]['scanner'])
        z={i:records[i].get('scores') for i in ids}
        pairs=[(a,b) for a,b in combinations(ids,2) if z[a] is not None and z[b] is not None]
        candidates+=15
        if not pairs:
            lost['insufficient_scans']+=1
            continue
        v=prepare_comparison(z,pairs)
        # A scanner has no chronological precedence over another. For the spread
        # denominator, use the mean of all valid session logits within each person.
        for k in KINDS:
            if not within:
                v[k]['normalizer']=safe_mean(entry[k]['raw'] for entry in z.values() if entry is not None)
            else:
                v[k]['normalizer']=z[ids[0]][k]['raw'] if z[ids[0]] is not None else None
        observed.append(v)
        valid_pairs+=len(pairs)
    return dict(people=len(groups),contributing=len(observed),possible=candidates,pairs=valid_pairs,
                losses=dict(lost)),observed


def motion_pairs(records,which):
    validate_scores(records)
    require(which in CONDITIONS[1:],'Invalid motion condition')
    groups=defaultdict(dict)
    for r in records:
        p,k=r['person'],r['condition']
        require(k in CONDITIONS and k not in groups[p],'Unknown or duplicate motion condition')
        groups[p][k]=r.get('scores')
    observed=[]
    lost=Counter()
    for p,z in sorted(groups.items()):
        require(CONDITIONS[0] in z,'No original motion reference')
        a=CONDITIONS[0]
        if which not in z:
            lost['unacquired']+=1
        elif z[a] is None or z[which] is None:
            error='both_failed' if z[a] is None and z[which] is None else (
                'standard_failed' if z[a] is None else 'motion_failed')
            lost[error]+=1
        else:
            v=prepare_comparison(z,[(a,which)])
            for k in KINDS:
                v[k]['normalizer']=v[k]['raw_ref']
            observed.append(v)
    require(len(observed)+sum(lost.values())==len(groups),'Incorrect motion denominator')
    return dict(people=len(groups),contributing=len(observed),possible=len(groups),pairs=len(observed),
                losses=dict(lost)),observed


def bootstrap(n,seed,reps=stat.REPS):
    require(n>=1 and 1<=reps<=100_000,'No people to resample')
    rng=np.random.Generator(np.random.PCG64(seed))
    return np.vstack([np.arange(n),rng.integers(0,n,(reps,n))])


def summarize(values,seed,reps=stat.REPS):
    if not values:
        return None
    n=len(values)
    ids=bootstrap(n,seed,reps)
    groups={}
    for arm in KINDS:
        summary={}
        for name in FEATURES:
            data=np.array([v[arm][name] for v in values],float)
            require(not np.isinf(data).any() and (np.isfinite(data).all() or np.isnan(data).all()),
                    'Inconsistent score availability')
            v=data[ids]
            summary[name]=v.mean(1)
            if name in ('raw_ref','raw_alt','score_ref','score_alt'):
                summary[name+'_sd']=v.std(1,ddof=1) if n>1 else np.full(reps+1,np.nan)
        reference=np.array([v[arm]['normalizer'] for v in values],float)
        require(not np.isinf(reference).any(),'Invalid logit spread')
        sd=np.full(reps+1,np.nan)
        if n>1 and np.isfinite(reference).all():
            sampled=reference[ids]
            sd=sampled.std(1,ddof=1)
            sd[np.ptp(sampled,axis=1)==0]=0.
        summary['reference_sd']=sd
        summary['relative']=stat.ratio(summary['raw_drift'],sd)
        groups[arm]=summary
    return stat.summarize(groups,(('V','E'),))


def evaluate(records,study,groups=None,reps=stat.REPS):
    require(study in SOURCES,'Invalid technical exposure')
    kinds={}
    if study=='harmony':
        require(groups is not None and set(groups)=={'across','within'},'Missing scanner links')
        for k,g in groups.items():
            kinds[k]=scanner_pairs(records,g,k=='within')
    else:
        require(groups is None,'Motion pairs require conditions')
        kinds={k:motion_pairs(records,k) for k in CONDITIONS[1:]}
    checks={}
    for i,(key,(flow,v)) in enumerate(kinds.items()):
        checks[key]=dict(**flow,analysis=summarize(v,67190+i,reps))
    ok=[r for r in records if 'scores' in r]
    require(all(r['scores'] is not None for r in ok),'Use an absent score for a failed acquisition')
    return dict(acquired=len(records),scored=len(ok),failed=len(records)-len(ok),
                replays=max((r['error'] for r in ok),default=None),conditions=checks,reps=reps)


def track(root,study):
    require(study in SOURCES,'Invalid source')
    earlier=original.identity(root,study)
    if study=='motion':
        require(read(root/'motion-transfer/summary.json')['method']==motion_transfer.dependencies(root),
                'Incomplete original R3 replay')
        earlier['r3']=digest(root/'motion-transfer/summary.json')
    return dict(core=ex.signature(root),earlier=earlier,code=digest(Path(__file__)),study=study)


def analyze(root,study,heads,reference):
    groups=None
    if study=='harmony':
        rows=read(root/'harmony-tensors/index.json')['scans']
        first,same=harmony_evaluate.groups(rows)
        require(len(first)==20 and len(same)==9,'Changed scanner cohort')
        keys={}
        for row in rows:
            keys.setdefault(row['participant'],len(keys))
        require(set(keys)==set(first),'Scanner group missing first run')
        groups=dict(across={keys[k]:v for k,v in first.items()},
                    within={keys[k]:v for k,v in same.items()})
        source=original.harmony(root)
    else:
        require(study=='motion','Unexpected cohort')
        source=original.motion(root)
    records=[]
    for i,(pid,condition,x,score,_) in enumerate(source):
        record=dict(person=pid,condition=condition)
        if study=='harmony':
            subject=rows[i]
            require(pid==keys[subject['participant']],'Wrong scanner group')
            record.update(scanner=subject['scanner'],run=subject['run'])
        if x is not None:
            require(x.shape==(10,64,64,64) and x.dtype==np.float32 and np.isfinite(x).all(),
                    'Unexpected saved tensor')
            p=float(reference.predict(x)[0][0])
            require(abs(p-score)<=1.e-6 and (p>=reference.threshold)==(score>=reference.threshold),
                    'Stored P1 prediction not reproduced')
            record.update(error=abs(p-score),scores={k:heads[k].score(x) for k in KINDS})
        records.append(record)
        if (i+1)%25==0:
            print('L1',study,i+1,'original acquisitions checked',flush=True)
    require(len(records)=={'harmony':165,'motion':436}[study] and len({r['person'] for r in records})
            =={'harmony':20,'motion':148}[study],'Unexpected technical participant count')
    return records,groups


def run(root,study):
    torch.set_num_threads(2)
    out=root/train.FOLDER
    private(out/'results')
    spec=track(root,study)
    obj,proof,_,_=lock.verify(root,out)
    cuts=obj['calibrations']
    heads=ex.models(out,proof,cuts,scheme.ALL,KINDS)
    pilot=freeze.verify_lock(root/'tensors',root/'run')
    require(pilot['candidate']=='E' and digest(root/'run/lock.json')==
            (root/'selection.sha256').read_text().strip(),'Pilot comparator changed')
    reference=inference.Ensemble.load(root/'run/frozen/E.pt',pilot['arms']['E']['sha256'])
    rows,groups=analyze(root,study,heads,reference)
    analysis=evaluate(rows,study,groups)
    require(track(root,study)==spec,'Changed study inputs')
    path=out/'results'
    ex.pin(path/(study+'-records.json'),rows)
    ex.pin(path/(study+'.json'),dict(records=ex.canonical(rows),method=spec,**analysis))
    print('Final L1 models compared in',study,'on',analysis['scored'],'of',analysis['acquired'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('study',choices=SOURCES)
    args=p.parse_args()
    run(args.root,args.study)
