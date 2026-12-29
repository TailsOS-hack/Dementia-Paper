"""WHV-M2B. Finite-sample sensitivity to missing research scores in the MiND study.

No new classifier inference, imputed records, recalibration or threshold changes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import math
from pathlib import Path

import nibabel as nib
import numpy as np

from cortex import anatomy,geometry,inference,scan
from cortex.study import (mind, mind_coordinates as coords, mind_stats as stats,
                          harmony_prepare, attribution as xi, overlap, mind_fetch)
from cortex.study.cache import private,write_json
from cortex.study.freeze import verify_lock
from cortex.study.overlap import read
from cortex.study.prepare import require,digest

GROUPS=('MCI','CN')
CODES=('strict',)+coords.CODES
RADII=('0','0.05','0.10','0.20','1')


def check_value(p):
    require(p is None or (type(p) in (int,float) and math.isfinite(p) and 0<=p<=1),
            'Only finite unit-interval scores or explicit missing values are allowed')


def group_data(values):
    require(len(values)>0,'Empty group')
    for v in values:
        check_value(v)
    valid=[Fraction(v) for v in values if v is not None]
    missing=Fraction(len(values)-len(valid),len(values))
    observed=sum(valid,Fraction())/len(valid) if valid else None
    return missing,observed


def limits(a,b,d):
    """Exact bounds on the raw MCI minus CN contrast conditional on observed scores."""
    require(0<=d<=1,'Invalid sensitivity range')
    def endpoints(group):
        missing,m=group
        if m is None:
            require(missing==1 and d==1,'Mean undefined with all values missing')
            return Fraction(0),Fraction(1)
        return m-missing*min(d,m),m+missing*min(d,1-m)
    al,ah=endpoints(a)
    bl,bh=endpoints(b)
    return al-bh,ah-bl


def tie(a,b):
    """First zero crossing of piecewise linear endpoints. No numerical root tolerance."""
    require(a[1] is not None and b[1] is not None,'Observed means needed')
    if a[1]==b[1]:
        return Fraction(0)
    if a[1]<b[1]:
        return tie(b,a)
    previous=Fraction(0)
    low=a[1]-b[1]
    for d in sorted({a[1],1-b[1],Fraction(1)}):
        now=limits(a,b,d)[0]
        if now<=0:
            cut=previous+(d-previous)*low/(low-now)
            require(limits(a,b,cut)[0]==0,'Inconsistent crossing')
            return cut
        low,previous=now,d
    return None


def unadjusted(mci,cn):
    a,b=group_data(mci),group_data(cn)
    out=dict(available=[sum(v is not None for v in group) for group in (mci,cn)],
             total=[len(mci),len(cn)],observed=None,first_tie=None,common_missing=None,
             limits={'1':list(map(float,limits(a,b,Fraction(1))))})
    if a[1] is None or b[1] is None:
        return out
    out['observed']=float(a[1]-b[1])
    out['limits']={d:list(map(float,limits(a,b,Fraction(d)))) for d in RADII}
    cut=tie(a,b)
    out['first_tie']=None if cut is None else float(cut)
    base=(1-a[0])*a[1]-(1-b[0])*b[1]
    out['common_missing']=sorted([float(base),float(base+a[0]-b[0])])
    return out


def adjusted_limits(x,scores):
    """Extremize the MCI least squares coefficient over missing scores in [0,1]."""
    x=np.asarray(x,dtype='d')
    require(x.ndim==2 and x.shape[0]==len(scores) and x.shape[1]>=2 and
            np.isfinite(x).all() and np.all(x[:,0]==1) and
            set(x[:,1])<={0.,1.},'Invalid covariates')
    for v in scores:
        check_value(v)
    n,d=x.shape
    out=dict(n=n,observed=sum(p is not None for p in scores),estimable=False,bounds=None)
    if n<=d or len(set(x[:,1]))!=2 or np.linalg.matrix_rank(x)!=d:
        return out
    q,r=np.linalg.qr(x,mode='reduced')
    leverage=np.einsum('ij,ij->i',q,q)
    out['max_leverage']=float(leverage.max())
    if out['max_leverage']>=.5-1e-12:
        return out
    target=np.eye(d)[1]
    coefficients=np.linalg.solve(r.T,target)
    require(np.isfinite(coefficients).all(),'Nonfinite linear system solution')
    weights=np.einsum('ij,j->i',q,coefficients)
    require(np.allclose(np.einsum('ij,i->j',x,weights),target,atol=1e-10,rtol=0),'Unstable coefficient weights')
    known=np.array([p is not None for p in scores])
    original=np.asarray([p if p is not None else 0. for p in scores])
    fixed=math.fsum(weights*original)
    out['bounds']=[]
    for pick in (weights<0,weights>0):
        extreme=fixed+math.fsum(weights[~known&pick])
        fitted=np.linalg.lstsq(x,np.where(known,original,pick.astype(float)),rcond=None)
        require(fitted[2]==d and abs(fitted[0][1]-extreme)<1e-10,'Coefficient bound failed')
        out['bounds'].append(extreme)
    require(out['bounds'][0]<=out['bounds'][1],'Reversed limits')
    out['estimable']=True
    return out


def value(row):
    require(row['group'] in GROUPS and isinstance(row['accepted'],bool) and
            set(row['arms'])<=set(stats.ARMS) and (row['accepted'] or not row['arms']),
            'Invalid analysis group or acceptance')
    if 'E' not in row['arms']:
        return None
    p=row['arms']['E']['p']
    require(p is not None,'Unmarked scoring failure')
    check_value(p)
    return p


def design(rows):
    eligible=[r for r in rows if r['scanner_upgrade']==stats.POST and r['sex'] in ('M','F')
              and r['age'] not in ('n/a','89+') and r['education_years'] not in ('n/a','Not Provided','')]
    x=[[1.,int(r['group']=='MCI'),float(r['age'])-70,int(r['sex']=='F'),
        float(r['education_years'])-16] for r in eligible]
    return np.asarray(x,'d').reshape(-1,5),[value(r) for r in eligible]


def additions(original,current):
    require(len(original)==len(current),'Unmatched samples')
    old=[]
    new=[]
    for p,q in zip(original,current,strict=True):
        check_value(p)
        check_value(q)
        if p is not None:
            require(q==p,'Original score changed')
            old.append(p)
        elif q is not None:
            new.append(q)
    out=dict(retained=len(old),added=len(new),change=None)
    if old:
        m=math.fsum(old)/len(old)
        shift=math.fsum(old+new)/(len(old)+len(new))-m
        delta=(math.fsum(new)/len(new)-m)*len(new)/(len(old)+len(new)) if new else 0.
        require(abs(shift-delta)<1e-12,'Composition check failed')
        out['change']=shift
    return out


def analyze(records,reference):
    require(set(records)==set(reference)==set(CODES),'Missing analysis convention')
    post={k:[r for r in rows if r['scanner_upgrade']==stats.POST] for k,rows in records.items()}
    first=post['strict']
    fields=('digest','pixel','group','age','sex','education_years','scanner_upgrade')
    require(len(first)==len({row['digest'] for row in first}) and
            Counter(r['group'] for r in first)=={'MCI':49,'CN':158},'Changed post-period sample')
    groups={}
    for name,rows in post.items():
        require(len(rows)==len(first) and all(r[k]==v[k] for r,v in zip(rows,first,strict=True)
                                               for k in fields),'Mismatched grouping or order')
        groups[name]={g:[value(r) for r in rows if r['group']==g] for g in GROUPS}
    out={}
    for name,rows in post.items():
        data=groups[name]
        raw=unadjusted(*[data[k] for k in GROUPS])
        prior=reference[name]
        require(raw['available']==prior['post']['n'] and
                abs(raw['observed']-prior['post']['estimate'])<1e-12,'Post contrast changed')
        added={g:additions(groups['strict'][g],data[g]) for g in GROUPS}
        direct=raw['observed']-reference['strict']['post']['estimate']
        require(abs(added['MCI']['change']-added['CN']['change']-direct)<1e-12,'Shift differs')
        x,p=design(rows)
        obs=np.array([s is not None for s in p])
        model=adjusted_limits(x[obs],[s for s in p if s is not None])
        target=prior['adjusted_post']
        require(model['n']==target['n'],'Covariate denominator changed')
        if target['estimable']:
            require(model['estimable'] and all(abs(v-target['estimate'])<1e-10 for v in model['bounds']),
                    'Original coefficient changed')
        out[name]=dict(raw=raw,adjusted=adjusted_limits(x,p),composition=added)
        if name in coords.CODES:
            shared=[]
            for g in GROUPS:
                pairs=list(zip(*[groups[k][g] for k in coords.CODES],strict=True))
                shared.append([s for s,pair in zip(data[g],pairs,strict=True) if None not in pair])
            selected=unadjusted(*shared)
            out[name]['intersection']=dict(n=selected['total'],contrast=selected['observed'])
    return out


def sources(root):
    """Reconstruct all three analyses from the frozen reports and stored rows."""
    original=root/'mind-scores'
    second=root/'mind-coordinates'
    lock=verify_lock(root/'tensors',root/'run')
    require(lock['candidate']=='E','Unexpected primary selection')
    initial=read(original/'summary.json')
    changes=read(second/'summary.json')
    require(initial['version']=='WHV-M2' and changes['version']=='WHV-M2S',
            'Unexpected parent reports')
    main=initial['summary']
    alternative=changes['summary']
    t={k:lock['arms'][k]['calibration']['threshold'] for k in stats.ARMS}
    require(main['thresholds']==t,'Different original cutoffs')
    def signatures(modules):
        return {m.__name__:digest(Path(m.__file__)) for m in modules}
    reference=dict(release=digest(root/'mind/inventory.json'),checks=digest(root/'overlap/complete.json'),
                   code=digest(Path(mind.__file__)),lock=digest(root/'run/lock.json'),atlas=anatomy.MODEL_DIGEST,
                   modules=signatures((anatomy,geometry,scan,stats,xi,mind_fetch,overlap)))
    require(read(original/'method.json')==initial['session']==reference,'Source release or method changed')
    roster=mind.audit(root)
    method=dict(original=digest(original/'summary.json'),code=digest(Path(coords.__file__)),
                releases=reference['release'],atlas=reference['atlas'],
                sources=signatures((mind,geometry,scan,anatomy,stats,xi,inference,harmony_prepare)),
                records=[digest(original/f'{i:03}.json') for i,_,__ in roster])
    require(len(roster)==282 and read(second/'method.json')==changes['method']==method,
            'Changed coordinate method or input records')
    rows={k:[] for k in CODES}
    exclusions=Counter()
    files={}
    paired=[]
    for j,(i,source,meta) in enumerate(roster):
        r=read(original/f'{i:03}.json')
        require(i==j and all(r[k]==v for k,v in meta.items()),'Original index mismatch')
        value(r)
        rows['strict'].append(r)
        if r.get('failure')!='Ambiguous release axes':
            for k in coords.CODES:
                rows[k].append(r)
            continue
        try:
            _,distance=coords.transforms(nib.load(source))
        except ValueError as err:
            exclusions[str(err)]+=1
            for k in coords.CODES:
                rows[k].append(dict(r,failure=str(err)))
            continue
        for k in coords.CODES:
            file=second/f'{k}-{i:03}.json'
            require(file.is_file() and not file.is_symlink(),'Missing technical record')
            item=read(file)
            require(item['transform']==k and item['distance']==distance and
                    all(item[f]==v for f,v in meta.items()),'Mismatched technical record')
            files[file.name]=digest(file)
            rows[k].append(item)
        a,b=(value(rows[k][-1]) for k in coords.CODES)
        if a is not None and b is not None:
            paired.append((a,b))
    expected={f.name for k in coords.CODES for f in second.glob(k+'-*.json')}
    require(set(files)==expected and len(files)==242 and sum(exclusions.values())==16,
            'Changed sensitivity denominator')
    rebuilt={name:stats.summarize(table,t) for name,table in rows.items()}
    baseline=rebuilt['strict']
    baseline['failures']=dict(Counter(r['failure'] for r in rows['strict'] if not r['accepted']))
    check={k:rebuilt[k] for k in coords.CODES}
    check.update(differences=len(files)//2+sum(exclusions.values()),excluded=dict(exclusions),
                 paired=coords.compare(paired,t['E']))
    require(baseline==main and check==alternative,'Disagreement with parent analyses')
    proof=dict(code=digest(Path(__file__)),original=method['original'],
               sensitivity=digest(second/'summary.json'),records=files)
    return rows,rebuilt,proof


def run(root):
    out=root/'mind-selection'
    private(out)
    rows,previous,method=sources(root)
    result=analyze(rows,previous)
    payload=dict(version='WHV-M2B',method=method,summary=result)
    path=out/'summary.json'
    if path.exists():
        require(read(path)==payload,'Prior sensitivity report differs. Preserve original.')
    else:
        write_json(path,payload)
    print('Verified two parent reports and three selection analyses. No new scores.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
