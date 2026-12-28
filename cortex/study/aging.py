"""WHV-A1 · prespecified demographic and site checks outside the training sample.

No AD/CN labels enter this analysis. Private arrays are discarded after scoring.
The versioned status files contain sensitive information and stay outside Git.
"""
from __future__ import annotations
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import time
import nibabel as nib
import numpy as np
import torch
from cortex import anatomy,geometry,scan
from cortex.inference import Ensemble
from cortex.study import aging_fetch as release, attribution as xi
from cortex.study.cache import private,write_json
from cortex.study.freeze import verify_lock
from cortex.study.harmony_prepare import volume
from cortex.study.prepare import require,digest
from cortex.study.statistics import exact


def roster(root,tensors,mci,harmony):
    table,paths=release.metadata(root)
    info=json.loads((root/'inventory.json').read_text())
    scans=info['scans']
    require(info['release']==release.DOI and info['tree']==release.COMMIT and info['meta']==release.HASHES,
            'Unexpected release')
    require(len({s['digest'] for s in scans})==len(scans)==301,'Missing or repeated T1')
    development=json.loads((tensors/'index.json').read_text())['participants']
    secondary=json.loads((mci/'index.json').read_text())['scans']
    technical=json.loads((harmony/'inventory.json').read_text())['scans']
    seen={d['sha256'] for d in development+secondary}|{d['digest'] for d in technical}
    require(not seen.intersection({s['digest'] for s in scans}),'Image also present in previously used cohort')
    require([p.split('/')[0] for p in paths]==[s['participant'] for s in scans],
            'Participant matching failure')
    for i,r in enumerate(scans):
        require(r['file']==f'{i:03}.nii.gz','Unexpected file key')
        m=table[r['participant']]
        yield i,r,{k:m[k] for k in ('site','agegroup','sex','age','education','openneuro')}


def compare(rows,matched_age=False,exclude_repeat=False,reps=10000):
    """Age difference averages two within-site differences with equal weights."""
    rng=np.random.default_rng(30941)
    strata={}
    for site in ('1','2'):
        for age in ('O','Y'):
            p=[r['p'] for r in rows if r['accepted'] and r['site']==site and r['agegroup']==age and
               (not exclude_repeat or r['openneuro']=='0') and (not matched_age or age!='O' or
                (r['age']!='89+' and 56<=float(r['age'])<=89))]
            if len(p)<2:
                return dict(estimable=False)
            strata[(site,age)]=np.r_[np.mean(p),rng.choice(p,(reps,len(p)),replace=True).mean(axis=1)]
    totals={'older_minus_younger':((strata['1','O']-strata['1','Y'])+
                                   (strata['2','O']-strata['2','Y']))/2,
            'older_site_difference':strata['1','O']-strata['2','O'],
            'ithaca_age_difference':strata['1','O']-strata['1','Y'],
            'toronto_age_difference':strata['2','O']-strata['2','Y']}
    result=dict(estimable=True)
    for k,v in totals.items():
        result[k]=dict(estimate=float(v[0]),ci=np.quantile(v[1:],[.025,.975]).tolist())
    return result


def describe(rows,t):
    ok=[r for r in rows if r['accepted']]
    s=xi.summary([r['p'] for r in ok])
    pos=sum(r['p']>=t for r in ok)
    return dict(total=len(rows),accepted=len(ok),failed=len(rows)-len(ok),
                fraction=pos/len(ok) if ok else None,interval=exact(pos,len(ok)),above=pos,
                coverage=len(ok)/len(rows) if rows else None,score=s,
                blank_maps=sum(not r['positive'] for r in ok),
                missing_sex=sum(r['sex']=='n/a' for r in rows),
                missing_education=sum(r['education']=='n/a' for r in rows),
                age_topcoded=sum(r['age']=='89+' for r in rows),
                other_release=sum(r['openneuro']=='1' for r in rows))


def summarize(rows,t):
    result=dict(groups={},comparisons=compare(rows),matched_age=compare(rows,matched_age=True),
                no_reported_reuse=compare(rows,exclude_repeat=True),
                failures=dict(Counter(r['failure'] for r in rows if not r['accepted'])),
                overall=describe(rows,t),threshold=t)
    result['max_parity']=max((r['parity'] for r in rows if r['accepted']),default=None)
    for age in ('O','Y'):
        group=[r for r in rows if r['agegroup']==age]
        r=describe(group,t)
        accepted=[z for z in group if z['accepted']]
        r['sex']={s:describe([z for z in group if z['sex']==s],t) for s in ('M','F')}
        r['sites']={name:describe([z for z in group if z['site']==k],t)
                    for k,name in [('1','Ithaca'),('2','Toronto')]}
        r['associations']={}
        for key in ('age','education',*geometry.CHANNELS[2:]):
            pairs=[(float(z[key]),z['p']) for z in accepted if z[key] not in ('n/a','89+')]
            corr=xi.signed_rank(np.array([x for x,_ in pairs]),np.array([p for _,p in pairs]))
            r['associations'][key]=dict(n=len(pairs),rho=corr)
        result['groups'][age]=r
    return result


def one(subject,raw,matrix,net):
    structures,case=scan.analyze(raw,matrix)
    x=case.features
    require(case.coverage['brain']==case.coverage['covered'],'Coverage mismatch')
    item=net.explain(x if net.arm=='E' else x[:1])
    fractions=x[2:].sum((1,2,3),dtype='d')/x[1].sum(dtype='d')
    subject.update(accepted=True,p=item.probability,coverage=case.coverage,parity=item.error,
                   positive=item.display(x[1]>.1,'AD') is not None)
    subject.update({k:float(v) for k,v in zip(geometry.CHANNELS[2:],fractions)})


def score(tensors,run,mci,harmony,root,out,start=0,stride=1):
    private(out)
    require(stride>0 and 0<=start<stride,'Choose a nonoverlapping processing shard')
    torch.set_num_threads(2)
    lock=verify_lock(tensors,run)
    arm=lock['candidate']
    net=Ensemble.load(run/'frozen'/f'{arm}.pt',lock['arms'][arm]['sha256'])
    info=dict(data=digest(root/'inventory.json'),lock=digest(run/'lock.json'),
              method=digest(Path(__file__)),release=digest(Path(release.__file__)),
              metrics=digest(Path(xi.__file__)),geometry=digest(Path(geometry.__file__)),
              inference=digest(Path(scan.__file__)),atlas=anatomy.MODEL_DIGEST,
              segmentation=digest(Path(anatomy.__file__)),mci=digest(mci/'index.json'),
              technical=digest(harmony/'inventory.json'))
    status=out/'method.json'
    if status.exists():
        require(json.loads(status.read_text())==info,'Inputs changed. Use a fresh directory')
    else:
        write_json(status,info)
    cases=list(roster(root,tensors,mci,harmony))
    people=json.loads((tensors/'index.json').read_text())['participants']
    development={r['pixel'] for r in people}
    seen=set(development)
    for i,src,meta in cases[start::stride]:
        begin=time.monotonic()
        file=root/'images'/src['file']
        require(digest(file)==src['digest'],'Scan digest changed')
        entry=out/f'{i:03}.json'
        if entry.exists():
            row=json.loads(entry.read_text())
            require(row['digest']==src['digest'] and all(row[k]==v for k,v in meta.items()),
                    'Changed acquisition or demographics')
        else:
            row=dict(meta,accepted=False,digest=src['digest'])
            v=nib.as_closest_canonical(nib.load(file))
            canonical=np.ascontiguousarray(v.get_fdata(dtype=np.float32).T)
            row['pixel']=hashlib.sha256(canonical).hexdigest()
            del v,canonical
            require(row['pixel'] not in seen,'Previously used pixel data')
            try:
                raw,matrix=volume(file)
                one(row,raw,matrix,net)
                del raw
            except ValueError as exc:
                row['failure']=str(exc)[:200]
            row['seconds']=time.monotonic()-begin
            write_json(entry,row)
        require(row['pixel'] not in seen,'Duplicated image content')
        seen.add(row['pixel'])
        print(f'Age and site study · item {i+1}/301 recorded · {time.monotonic()-begin:.1f} s',flush=True)
    if all((out/f'{i:03}.json').exists() for i,_,_ in cases):
        rows=[json.loads((out/f'{i:03}.json').read_text()) for i,_,_ in cases]
        for row,(_,s,m) in zip(rows,cases):
            require(row['digest']==s['digest'] and all(row[k]==v for k,v in m.items()),'Roster mismatch')
        all_pixels={r['pixel'] for r in rows}
        require(len(all_pixels)==301 and all_pixels.isdisjoint(development),'Repeated image content')
        result=summarize(rows,net.threshold)
        write_json(out/'summary.json',dict(version='WHV-A1',method=info,summary=result))
        print('Full age and site report complete. No diagnostic labels used.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('tensors','run','mci','harmony','root','out'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stride',type=int,default=1)
    a=parser.parse_args()
    score(a.tensors,a.run,a.mci,a.harmony,a.root,a.out,a.start,a.stride)
