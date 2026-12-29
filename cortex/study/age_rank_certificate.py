"""Post hoc WHV-P3/P4 arithmetic check after one failed age-only tie.

No change to any prior estimator, score, tie rule, matching or reported value.
The rank in a one-predictor centered penalized logistic model has an integer
certificate when the training and held-out observations are whole years.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import torch

from cortex.study import ranking_verification as base
from cortex.study.prepare import digest, require
from cortex.study.overlap import read


FOLDER='ranking-certificate'
PLAN=Path(__file__).resolve().parents[2]/'docs/whole-volume/age-rank-certificate.md'


def certificate(x,y,pos,neg):
    """Exact sign of (mean AD age − mean CN age) × (held AD age − held CN age)."""
    x,y=np.asarray(x),np.asarray(y)
    require(y.ndim==1 and x.shape==(len(y),1) and 4<=len(y)<=10000 and
            x.dtype.kind in 'iuf' and np.isfinite(x).all() and
            np.all((x>=0)&(x<=150)) and np.array_equal(x,x.astype(int)),
            'Expected integer years for one variable')
    require(all(isinstance(i,(int,np.integer)) and not isinstance(i,(bool,np.bool_))
                and 0<=i<len(y) for i in (pos,neg)) and
            np.isin(y,[0,1]).all() and y[pos]==1 and y[neg]==0,
            'Expected one excluded case and one excluded control')
    values=[[int(t[0]) for i,t in enumerate(x) if i not in (pos,neg) and y[i]==label]
            for label in (1,0)]
    a,b=map(len,values)
    require(min(a,b)>0,'Both training classes required')
    difference=b*sum(values[0])-a*sum(values[1])
    gap=int(x[pos,0])-int(x[neg,0])
    signed=difference*gap
    return dict(vote=1. if signed>0 else 0. if signed<0 else .5,
                flat=difference==0,same=gap==0,ad=a,cn=b)


def intercept(ad,cn):
    """Check the intercept separately when the unique minimizing slope is zero."""
    require(type(ad) is int and type(cn) is int and min(ad,cn)>0 and ad+cn<=10000,
            'Invalid group sizes')
    with localcontext() as ctx:
        ctx.prec=70
        def residual(b):
            return Decimal(ad+cn)/(1+(-b).exp())-ad+b/100
        lo,hi=Decimal(-16),Decimal(16)
        require(residual(lo)<0<residual(hi),'Missing bracket')
        for _ in range(180):
            m=(hi+lo)/2
            if residual(m)>0:
                hi=m
            else:
                lo=m
        require(0<hi-lo<Decimal('1e-50') and residual(lo)<=0<=residual(hi),
                'Intercept calculation failed')
        return float((lo+hi)/2)


def verify_age(x,y,pos,neg):
    proof=certificate(x,y,pos,neg)
    ref=base.paired_ranking.controls(x,y,(int(pos),int(neg)))
    alternate=base.explicit(x,y,pos,neg)
    newton=base.check.margins(x,y,pos,neg)
    z=np.stack([ref,alternate,newton])
    require(z.shape==(3,2) and np.isfinite(z).all(),'Incomplete age comparison')
    observed=base.check.orders(z[:,0],z[:,1])
    require(observed[0]==observed[1]==proof['vote'],
            'Original or explicit ranking differs from exact direction')
    absolute=np.abs(z[1:]-z[0])
    relative=absolute/np.maximum(1.,np.abs(z[0]))
    require(relative[0].max()<1.e-5 and relative[1].max()<1.e-4,
            'Age control scores differ materially')
    mismatch=bool(observed[2]!=proof['vote'])
    gap=abs(float(newton[0]-newton[1]))
    require(not mismatch or (proof['flat'] and not proof['same']),
            'Unexplained Newton difference')
    residual=0.
    if proof['flat']:
        target=intercept(proof['ad'],proof['cn'])
        residual=float(np.abs(newton-target).max())
        require(residual<1.e-10 and gap<1.e-10,
                'Newton logits differ from the unique constant fit')
    # Return the original vote unchanged. In particular, no logit is rounded.
    return (float(observed[0]),absolute.max(1),relative.max(1),
            dict(flat=proof['flat'],same=proof['same'],mismatch=mismatch,
                 gap=gap if mismatch else 0.,residual=residual,alternative=float(observed[2])))


def checked_controls(features,y,p,c):
    """Keep the original simultaneous checks for all five non-age controls."""
    require(set(features)==set(base.freeze.CONTROLS) and 'age' in features,'Wrong controls')
    counts=Counter()
    affected=0
    absolute=np.zeros(2)
    relative=np.zeros(2)
    rankings={}
    rows=[]
    for name in base.freeze.CONTROLS:
        a=np.empty((len(p),len(c)))
        for i,pos in enumerate(p):
            for j,neg in enumerate(c):
                if name=='age':
                    a[i,j],ab,rel,row=verify_age(features[name],y,pos,neg)
                    rows.append(row)
                else:
                    a[i,j],ab,rel,w=base.compare_control(features[name],y,pos,neg)
                    counts.update(w)
                    affected+=int(bool(w))
                absolute=np.maximum(absolute,ab)
                relative=np.maximum(relative,rel)
        rankings[name]=a
    details=dict(absolute=absolute.tolist(),relative=relative.tolist(),
                 warnings=dict(counts),affected=affected)
    alternate=sum(r['alternative'] for r in rows)/len(rows)
    note=dict(checked=len(rows),strict_mismatches=sum(r['mismatch'] for r in rows),
              max_gap=max(r['gap'] for r in rows),constant_error=max(r['residual'] for r in rows),
              flat=sum(r['flat'] for r in rows),same_age=sum(r['same'] for r in rows),
              original=float(rankings['age'].mean()),newton=alternate)
    return rankings,details,note


def method(root):
    return dict(**base.signatures(root),certificate=digest(Path(__file__)),plan=digest(PLAN))


def confirm(root):
    sig=method(root)
    data,features=base.inputs(root)
    y=data.y.numpy().astype(int)
    locked=base.freeze.features(root/'tensors',base.fit.manifest(root/'tensors'),'train')
    require(all(np.array_equal(v,locked[k]) for k,v in features.items()),'Feature input mismatch')
    p,c=[np.flatnonzero(y==k) for k in (1,0)]
    ids=32*p[:,None]+c
    a,category=features['age_code'].T
    require(np.array_equal(a,features['age'][:,0]),'Age disagreement')
    distance=np.abs(a[p,None]-a[None,c])
    gap=np.where((category[p,None]==category[None,c])&(distance<=5),distance,-1).astype(int)
    eligible=gap>=0
    p3,keys,_=base.read_models(root/'paired-ranking',('A','B'),data,ids)
    votes,seeds={},{}
    for k,v in p3.items():
        votes[k],seeds[k]=base.merge(v)
    controls,details,note=checked_controls(features,y,p,c)
    require(note['checked']==231 and note['strict_mismatches']==1 and note['flat']==1,
            'Prior age-only numerical issue was not reproduced')
    votes.update(controls)
    n=base.complete(votes,seeds,read(root/'paired-ranking/summary.json')['summary'])
    print('P3 · original arithmetic disagreement reproduced and all 231 age ranks certified',flush=True)
    p4,subset,worst=base.read_models(root/'matched-ranking',('E','regional_only','spatial_only'),
                                     data,np.where(eligible,ids,-1))
    require(all(keys[k]==v for k,v in subset.items()),'Assignment mismatch')
    for k,v in p4.items():
        votes[k]=base.score_matrix(v,eligible)
    report=base.matched(votes,gap,read(root/'matched-ranking/summary.json')['summary'])
    require(method(root)==sig,'Changed evidence during calculation')
    target=root/FOLDER
    base.private(target)
    base.store.store(target/'summary.json',dict(method=sig,controls=231*len(features),complete=n,
                     component_error=worst,matched=report,arithmetic=details,age=note))
    print('P4 · original estimates, resampling and disjoint matchings verified',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    confirm(args.root)
