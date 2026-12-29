"""Separate recalculation of WHV-P2, I1 and G1 clinical study tables.

This companion imports no classifier, image library or shared statistical code.
Run only on the protected study records. Never publish individual entries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import comb, isclose, isfinite
from pathlib import Path
from statistics import fmean

import numpy as np


LEVELS=('clean','field','resolution','motion')


def verify(ok):
    if not ok:
        raise ValueError('Clinical records do not reproduce the expected analysis')


def equal(a,b):
    if a is None or b is None:
        verify(a is b)
    elif isinstance(a,(tuple,list)):
        verify(len(a)==len(b))
        for v,w in zip(a,b,strict=True):
            equal(v,w)
    else:
        verify(isclose(a,b,rel_tol=0.,abs_tol=1.e-10))


def upper_tail(k,n,p):
    return sum(comb(n,t)*p**t*(1-p)**(n-t) for t in range(k,n+1))


def lower(k,n):
    if not k:
        return 0.
    a,b=0.,1.
    for _ in range(55):
        middle=.5*(a+b)
        if upper_tail(k,n,middle)<.025:
            a=middle
        else:
            b=middle
    return .5*(a+b)


def metrics(y,scores,cutoffs):
    """Explicit comparisons. Failures count against the appropriate class."""
    verify(len(y)==len(scores)==len(cutoffs) and set(y)=={0,1})
    keep=[(k,s,t) for k,s,t in zip(y,scores,cutoffs,strict=True) if s is not None]
    verify(all(isfinite(s) and 0<=s<=1 for _,s,_ in keep) and
           all(isfinite(t) and 0<=t<=1 for t in cutoffs))
    a,b=([s for j,s,_ in keep if j==k] for k in (1,0))
    tp,fp,tn,fn=(sum(k==true and (s>=t)==call for k,s,t in keep)
                 for true,call in [(1,1),(0,1),(0,0),(1,0)])
    ad=sum(y)
    n=len(y)
    cn=n-ad
    m=len(keep)
    def interval(h,r):
        return [lower(h,r),1-lower(r-h,r)]
    roc=ap=None
    if a and b:
        roc=fmean(1. if x>z else .5 if x==z else 0. for x in a for z in b)
        ap=fmean(sum(s>=v for s in a)/sum(s>=v for s in a+b) for v in a)
    return dict(n=n,scored=m,coverage=m/n,ad=ad,cn=cn,tp=tp,tn=tn,fp=fp,fn=fn,
                ad_failed=ad-len(a),cn_failed=cn-len(b),correct=tp+tn,
                sensitivity=tp/ad,specificity=tn/cn,accuracy=(tp+tn)/n,
                sensitivity_ci=interval(tp,ad),specificity_ci=interval(tn,cn),
                balanced_accuracy=(tp/ad+tn/cn)/2,auroc=roc,auprc=ap,
                brier=fmean((s-k)**2 for k,s,_ in keep) if m else None,
                ppv=tp/(tp+fp) if tp+fp else None,npv=tn/(tn+fn) if tn+fn else None,
                cutoffs=sorted(set(cutoffs)))


def bootstrap(y):
    """Represent each stratified sample by its vector of subject multiplicities."""
    counts=np.zeros((10000,len(y)),int)
    rng=np.random.Generator(np.random.PCG64(74511))
    for k in [0,1]:
        members=[i for i,v in enumerate(y) if v==k]
        which=rng.integers(0,len(members),(len(counts),len(members)))
        for j,i in enumerate(members):
            counts[:,i]=np.sum(which==j,axis=1)
    return counts


def estimates(values,counts,y,balanced):
    good=np.isfinite(values)
    values=np.asarray(values,float)
    if balanced:
        verify(good.all())
    n=int(sum(good))
    if not n:
        return dict(mean=None,n=0,missing=len(y),ci=None,valid_resamples=0)
    samples=np.vstack((np.ones(len(y),int),counts))
    result=np.zeros(len(samples))
    for c in ([0,1] if balanced else [None]):
        keep=good if c is None else (good&(np.asarray(y)==c))
        mass=samples[:,keep].sum(1)
        num=(samples[:,keep]*values[keep]).sum(1)
        result+=np.divide(num,mass,out=np.full(len(samples),np.nan),where=mass>0)
    if balanced:
        result/=2
    simulations=sorted(result[1:][np.isfinite(result[1:])].tolist())
    def percentile(f):
        pos=f*(len(simulations)-1)
        low=int(pos)
        fraction=pos-low
        return (1-fraction)*simulations[low]+fraction*simulations[low+1]
    ci=[percentile(.025),percentile(.975)] if n>1 and len(simulations)>1 else None
    return dict(mean=float(result[0]),n=n,missing=len(y)-n,ci=ci,
                valid_resamples=len(simulations) if ci else 0)


def paired(y,people,thresholds,summary):
    """Check every view, then rebuild the complete-participant contrasts."""
    verify(len(y)==len(people) and set(thresholds)==set(summary['arms']))
    arrays={}
    counts=bootstrap(y)
    checked=0
    def summary_check(x,prior):
        for k,number in x.items():
            equal(number,prior[k])
    for arm,t in thresholds.items():
        report=summary['arms'][arm]
        verify(set(report['views'])==set(LEVELS))
        for name in LEVELS:
            s=[r[name].get(arm) for r in people]
            verify(all((v is None)==('failure' in r[name]) for v,r in zip(s,people,strict=True)))
            summary_check(metrics(y,s,t),report['views'][name])
            checked+=1
        x=np.array([[r[k].get(arm) for k in LEVELS] for r in people],float)
        hit=np.isfinite(x)&((x>=np.array(t)[:,None])==np.array(y)[:,None])
        delta=x[:,1:]-x[:,0,None]
        ok=np.isfinite(delta)
        moves=np.where(ok,hit[:,1:]!=hit[:,0,None],np.nan)
        block=dict(absolute=abs(delta).mean(1),shift=delta.mean(1),
                   switch=moves.mean(1),clean_balanced=hit[:,0].astype(float),
                   stressed_balanced=hit[:,1:].mean(1))
        for k in ('absolute','shift','switch','stressed_balanced'):
            label='balanced' if k=='stressed_balanced' else k
            summary_check(estimates(block[k],counts,y,label=='balanced'),report['average'][label])
        arrays[arm]=block
    differences=summary['differences'] if 'differences' in summary else {'F_E':summary['difference']}
    for key,stored in differences.items():
        new,old=key.split('_')
        for measure,value in arrays[new].items():
            contrast=value-arrays[old][measure]
            summary_check(estimates(contrast,counts,y,measure.endswith('balanced')),stored[measure])
    return checked,len(differences)*5


def load(path):
    verify(path.is_file() and not path.is_symlink())
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check(root,key):
    folder=root/key/'results'
    block=load(folder/('summary.json' if key=='p2' else 'clinical.json'))
    lock=root/key/'lock.json'
    verify(block['selection']==digest(lock)==(root/(key+'-selection.sha256')).read_text().strip()
           and block['assessment']==digest(root/'p2/assessment/index.json'))
    path=folder/('records.json' if key=='p2' else 'clinical-records.json')
    if key!='p2':
        verify(block['records']==digest(path))
    records=load(path)
    roles=load(lock)['roles']
    roster=load(root/'tensors/index.json')['participants']
    verify(len(roster)==43 and len(roles)==32)
    results=[]
    required={'i1':{'I_J','I_F','J_F','F_E'},'g1':{'G_F','H_E','G_E'}}
    for stage,label in [('train','internal'),('val','historical_validation')]:
        ids=[i for i,r in enumerate(roster) if r['split']==stage]
        y=[roster[i]['y'] for i in ids]
        verify((len(ids),sum(y))==((32,21) if stage=='train' else (11,7)))
        rows=records[stage]
        verify([r['i'] for r in rows['people']]==ids and
               [r['role'] for r in rows['people']]==(roles if stage=='train' else [-1]*11))
        arms={'p2':'EF','i1':'EFIJ','g1':'EFGH'}[key]
        verify(set(rows['thresholds'])==set(arms))
        part=block['summary'][label]
        if key!='p2':
            verify(set(part['differences'])==required[key])
        else:
            verify('difference' in part and 'differences' not in part)
        results.append(paired(y,rows['people'],rows['thresholds'],part))
    return tuple(map(sum,zip(*results,strict=True)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('studies',choices=['p2','i1','g1'],nargs='+')
    args=parser.parse_args()
    for name in args.studies:
        n,k=check(args.root,name)
        print(f'{name} verified {n} condition tables and {k} paired estimates and intervals.')
