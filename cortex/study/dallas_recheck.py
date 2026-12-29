"""Independent arithmetic for D1 after the MRI-only seal and linked report.

No predictor, tuning or imputation. Rebuild the join, the continuous exposure
regressions, the follow-up contrasts and the FreeSurfer comparisons from the
pinned sources and protected MRI outputs. Write a verification receipt alone.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from math import fsum, isclose, isfinite, sqrt
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.special import stdtr
from scipy.stats import binom

from cortex.study.dallas_tables import HASHES


SIZES = {1:464, 2:300, 3:193}
REGIONS = ('Hippocampus','LatVent','ThalamusProper','Amygdala','InfLatVent')
BRAIN = ('cortex','white','lateral','hippocampus','inferior horn','amygdala','CSF','thalamus')
CONFOUNDERS = ('intercept','decade','decade2','male','education')
HERE = Path(__file__).resolve().parent
REPS = 10000


def guard(ok):
    if not ok:
        raise ValueError('Dallas verification failed. Withhold analysis and investigate locally.')


def read(path):
    guard(not path.is_symlink() and path.is_file())
    return json.loads(path.read_bytes())


def digest(path):
    guard(not path.is_symlink() and path.is_file())
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def match(left,right):
    """Tolerate only rounding and check actual shapes and missing values."""
    if isinstance(left,dict):
        guard(isinstance(right,dict) and set(left)==set(right))
        for k,v in left.items():
            match(v,right[k])
    elif isinstance(left,(list,tuple,np.ndarray)):
        guard(isinstance(right,(list,tuple,np.ndarray)) and len(left)==len(right))
        for x,y in zip(left,right,strict=True):
            match(x,y)
    elif left is None or isinstance(left,bool):
        guard(left is right)
    elif isinstance(left,(int,np.integer)):
        guard(type(right) is int and int(left)==right)
    elif isinstance(left,(float,np.floating)):
        guard(type(right) in (int,float) and isfinite(left) and isfinite(right)
              and isclose(left,right,rel_tol=1.e-9,abs_tol=1.e-10))
    else:
        guard(isinstance(left,str) and left==right)


def midranks(values):
    # Positions of the outside edges of each group of equal values.
    x = np.asarray(values,float)
    z = np.sort(x,axis=-1)
    guard(np.isfinite(z).all() and z.ndim==1)
    return (np.searchsorted(z,x,'left')+np.searchsorted(z,x,'right')+1)*.5


def correlation(a,b,adjust=None):
    x,y = map(lambda v:np.asarray(v,float),(a,b))
    guard(x.shape==y.shape and x.ndim==1 and np.isfinite(x).all() and np.isfinite(y).all())
    if not x.size or min(np.ptp(x),np.ptp(y))<=1.e-12:
        return None
    def residual(v):
        d = midranks(v)
        if adjust is None:
            return d-mean(d.tolist())
        q = np.linalg.qr(adjust,mode='reduced')[0]
        weights = np.einsum('ij,i->j',q,d)
        return d-np.einsum('ij,j->i',q,weights)
    u,v = residual(x),residual(y)
    den = sqrt(fsum(a*a for a in u)*fsum(b*b for b in v))
    if den<=1.e-10:
        return None
    return fsum(a*b for a,b in zip(u,v,strict=True))/den


def limits(n,k,ci):
    guard(0<=k<=n)
    if not n:
        guard(ci is None)
        return
    lo,hi = ci
    guard(0<=lo<=k/n<=hi<=1)
    if k:
        match(.025,float(binom.sf(k-1,n,lo)))
    else:
        guard(lo==0)
    if k<n:
        match(.025,float(binom.cdf(k,n,hi)))
    else:
        guard(hi==1)


def solve(x,y):
    """Householder QR. No normal equations or production pseudoinverse."""
    q,r = np.linalg.qr(x,mode='reduced')
    return np.linalg.solve(r,np.einsum('ij,i->j',q,y)),np.sum(q*q,axis=1)


def regression(doc,x,y,names):
    """HC3 variance equals the sum of squared delete-one coefficient changes."""
    x,y = np.asarray(x,float),np.asarray(y,float)
    n,p = x.shape
    guard(n==doc['n'] and p==len(names) and y.shape==(n,) and np.isfinite(y).all()
          and np.isfinite(x).all() and type(doc['estimable']) is bool)
    if n<30 or n<=p or np.ptp(y)<1.e-12 or np.linalg.matrix_rank(x)!=p:
        guard(not doc['estimable'])
        return None
    b,lev = solve(x,y)
    if max(lev)>=1-1.e-10:
        guard(not doc['estimable'])
        return None
    guard(doc['estimable'] and doc['df']==n-p and set(doc['terms'])==set(names))
    match(max(lev),doc['max_leverage'])
    deleted = np.empty((n,p))
    for i in range(n):
        keep = np.arange(n)!=i
        deleted[i] = solve(x[keep],y[keep])[0]
    errors = np.sqrt(np.sum((deleted-b)**2,axis=0))
    for j,key in enumerate(names):
        v = doc['terms'][key]
        match(b[j],v['beta'])
        match(errors[j],v['se'])
        l,h = v['ci']
        guard(isfinite(l) and isfinite(h) and l<=v['beta']<=h and v['se']>=0)
        match((h+l)*.5,v['beta'])
        if v['se']>1.e-12 and v['se']>1.e-10*abs(v['beta']):
            guard(abs(stdtr(n-p,(l-v['beta'])/v['se'])-.025)<1.e-7)
        else:
            guard(h-l<=10*v['se']+1.e-10)
    pred = np.einsum('ij,j->i',x,b)
    mu = mean(y.tolist())
    r2 = 1-fsum((u-v)**2 for u,v in zip(pred,y,strict=True))/fsum((v-mu)**2 for v in y)
    match(r2,doc['r2'])
    return r2


def covariates(rows):
    x=[]
    for r in rows:
        a=(r['age']-70)*.1
        x.append((1.,a,a*a,int(r['sex']=='m'),r['education']-16))
    return np.array(x,dtype=float).reshape(-1,5)


def association(rows,doc,kind='amyloid',age=True,lag=1.):
    """Sequential flow, then QR with explicit leave-one-out refits."""
    tests=[('outside_age',lambda r:age and not 56<=r['age']<=89),
           ('no_link_in_year',lambda r:kind not in r['measures']),
           ('over_half_year',lambda r:r['measures'][kind]['years']>lag),
           ('covariates_missing',lambda r:r['education'] is None or r['sex'] not in ('f','m')),
           ('unscored',lambda r:not r['accepted'])]
    guard(len(rows)==doc['initial']==len({r['key'] for r in rows}))
    flow={}
    for key,exclude in tests:
        keep=[r for r in rows if not exclude(r)]
        if len(keep)!=len(rows):
            flow[key]=len(rows)-len(keep)
        rows=keep
    match(flow,doc['excluded'])
    guard(doc['n']==len(rows))
    if len(rows)<2:
        guard(doc['estimable'] is False)
        return
    exposure=[r['measures'][kind]['value'] for r in rows]
    y=[r['p'] for r in rows]
    x=np.array(exposure,dtype=float)
    match(correlation(x,y),doc['rho'])
    match(mean(exposure),doc['mean'])
    match(stdev(exposure),doc['sd'])
    match(float(np.median([r['measures'][kind]['years'] for r in rows])),doc['lag_median'])
    if len(rows)<30 or min(np.ptp(x),np.ptp(y))<1.e-12:
        guard(doc['estimable'] is False and not any(k in doc for k in ('adjusted','unadjusted','age_only')))
        return
    zv=(x-mean(exposure))/stdev(exposure)
    z=covariates(rows)
    for name,p in [('unadjusted',1),('age_only',3),('adjusted',5)]:
        full=regression(doc[name],np.column_stack((z[:,:p],zv)),y,(*CONFOUNDERS[:p],'suvr_z'))
    if full is None:
        guard(doc['estimable'] is False)
        return
    base,_=solve(z,y)
    fits=np.einsum('ij,j->i',z,base)
    mu=mean(y)
    ss0=fsum((v-mu)**2 for v in y)
    base_r2=1-fsum((p-v)**2 for p,v in zip(fits,y,strict=True))/ss0
    guard(doc['estimable'] is True)
    match(base_r2,doc['confounder_r2'])
    match(full-base_r2,doc['delta_r2'])
    match(correlation(x,y,z),doc['partial_rho'])


def spread(v):
    if not len(v):
        return dict(n=0)
    x=np.array(v,float)
    guard(np.isfinite(x).all())
    l,m,h=np.percentile(x,[25,50,75])
    return dict(n=len(v),mean=mean(x.tolist()),median=float(m),iqr=[float(l),float(h)])


def describe(rows,t,doc):
    v=[r for r in rows if r['accepted']]
    p=[r['p'] for r in v]
    above=sum(x>=t for x in p)
    limits(len(v),above,doc['interval'])
    d=dict(n=len(rows),accepted=len(v),above=above,interval=doc['interval'],
           p=spread(p),age=spread([r['age'] for r in rows]),
           missing_education=sum(r['education'] is None for r in rows),
           missing_code_ethnicity=sum(r['ethnicity']=='n/a' for r in rows),
           failure=dict(Counter(r['failure'] for r in rows if not r['accepted'])),
           blank=sum(not r['positive'] for r in v),age_rho=correlation([r['age'] for r in v],p),
           coverage={key:sum(r['coverage'][key] for r in v)
                     for key in ('acquired','brain','covered','background')},
           max_parity=max((r['parity'] for r in v),default=None),
           missing_readout=sum(r['readout'] is None for r in v))
    d['fractions']={}
    for name in BRAIN:
        f=[r['fractions'][name] for r in v]
        d['fractions'][name]=dict(**spread(f),rho=correlation(f,p))
    match(d,doc)


def change(v,reps):
    d=spread(v)
    if not len(v):
        return dict(n=0,missing=0,mean=None,median=None,iqr=None,ci=None)
    d.update(missing=0,ci=None)
    if len(v)>=2:
        gen=np.random.Generator(np.random.PCG64(4816))
        # Counts are frequencies of each canonical row in a resample.
        b=[]
        for j in range(0,reps,181):
            k=min(181,reps-j)
            n=len(v)
            ix=gen.integers(n,size=(k,n))+n*np.arange(k)[:,None]
            w=np.bincount(ix.ravel(),minlength=k*n).reshape(k,n)
            b.extend(np.einsum('ij,j->i',w,np.asarray(v,float))/n)
        d['ci']=np.percentile(b,[2.5,97.5]).tolist()
    return d


def follow(first,later,t,doc,limited,reps):
    origin={r['key']:r for r in first}
    followup={r['key']:r for r in later}
    guard(len(origin)==len(first) and len(followup)==len(later) and set(followup)<=set(origin))
    start={k:r for k,r in origin.items() if not limited or 56<=r['age']<=89}
    valid=sorted(k for k in set(start)&set(followup) if start[k]['accepted'] and followup[k]['accepted'])
    times=[followup[k]['elapsed'] for k in valid]
    guard(all(isfinite(x) and x>0 for x in times))
    shifts=[followup[k]['p']-start[k]['p'] for k in valid]
    transitions=Counter((start[k]['p']>=t,followup[k]['p']>=t) for k in valid)
    n=transitions[False,True]+transitions[True,False]
    limits(len(valid),n,doc['interval'])
    result=dict(total=len(start),returned=len(set(start)&set(followup)),paired=len(valid),
                elapsed=spread(times),raw=change(shifts,reps),interval=doc['interval'],
                annual=change([v/y for v,y in zip(shifts,times,strict=True)],reps),
                threshold_changes=n,upwards=transitions[False,True])
    result['entry_by_retention']={key:spread([r['p'] for k,r in start.items()
                                            if r['accepted'] and (k in followup)==flag])
                                  for key,flag in [('returned',True),('absent',False)]}
    match(result,doc)


def volume_bootstrap(a,b,reps):
    """Weighted midranks after resampling paired records in bounded chunks."""
    n=len(a)
    gen=np.random.Generator(np.random.PCG64(49163))
    def ranks(x):
        # Work in the unique values' order to preserve exact categorical ties.
        _,code=np.unique(x,return_inverse=True)
        return code.reshape(-1)
    ca,cb=ranks(a),ranks(b)
    def scores(code,order):
        k=len(order)
        rows=np.arange(k)[:,None]*n
        bin_id=code[order]+rows
        count=np.bincount(bin_id.ravel(),minlength=k*n).reshape(k,n)
        mid=2*np.cumsum(count,axis=1)-count-n
        return mid.ravel()[bin_id].astype(float)
    values=[]
    bias=[]
    for j in range(0,reps,73):
        take=gen.integers(n,size=(min(73,reps-j),n))
        bias.extend(np.sum((a-b)[take],axis=1)/n)
        u,z=scores(ca,take),scores(cb,take)
        den=np.sqrt((u*u).sum(1)*(z*z).sum(1))
        ok=den>0
        values.extend((u*z).sum(1)[ok]/den[ok])
    return dict(bias_ci=np.percentile(bias,[2.5,97.5]).tolist(),rank_draws=len(values),
                rho_ci=np.percentile(values,[2.5,97.5]).tolist() if len(values)>=.95*reps else None)


def agreement(a,b,reps):
    a=np.asarray(a,dtype=float)
    b=np.asarray(b,dtype=float)
    guard(a.shape==b.shape and a.ndim==1 and np.all(np.isfinite(a+b)) and min(a,default=0)>=0
          and min(b,default=0)>=0)
    result=dict(n=len(a),zeros=[int((x==0).sum()) for x in (a,b)])
    if len(a)<2:
        return result
    ma,mb=mean(a.tolist()),mean(b.tolist())
    delta=(a-b).tolist()
    d,s=mean(delta),stdev(delta)
    rel=[abs((x-y)/y) for x,y in zip(a,b,strict=True) if y>0]
    numer=2*fsum((x-ma)*(y-mb) for x,y in zip(a,b,strict=True))
    denom=fsum((x-ma)**2+(y-mb)**2+(ma-mb)**2 for x,y in zip(a,b,strict=True))
    result.update(rho=correlation(a,b),bias=d,limits=[d-1.96*s,d+1.96*s],
                  ccc=numer/denom if denom else None,
                  median_are=float(np.median(rel)) if rel else None,means=[ma,mb])
    if reps:
        result.update(volume_bootstrap(a,b,reps))
    return result


def volumes(rows,reps):
    keep=[r for r in rows if r['accepted'] and 'structural' in r['measures']]
    regions={}
    for field in REGIONS:
        x,y=[np.array([group(r)[field] for r in keep],float).reshape(-1,2)
             for group in (lambda r:r['regions'],lambda r:r['measures']['structural'])]
        regions[field]=dict(bilateral=agreement(x[:,0]+x[:,1],y[:,0]+y[:,1],reps),
                            left=agreement(x[:,0],y[:,0],0),right=agreement(x[:,1],y[:,1],0),
                            lateralization=correlation(x[:,1]-x[:,0],y[:,1]-y[:,0]))
    return dict(n=len(keep),regions=regions)


def verify(waves,t,d,reps=REPS):
    """Reproduce all reported analyses. Keep only counts of verified units."""
    guard(set(waves)=={1,2,3} and 0<t<1 and t==d['threshold'] and reps>0)
    names={'entry','threshold','visits','principal','half_year','all_ages','repeated',
           'tau','annual','complete','measurements'}
    guard(set(d)==names and all(set(d[k])=={'1','2','3'} for k in ('visits','measurements'))
          and all(set(d[k])=={'2','3'} for k in ('repeated','annual'))
          and all(set(v)=={'all','matched'} for v in d['annual'].values()))
    first=waves[1]
    ids=[]
    for w in (1,2,3):
        v=waves[w]
        keys=[r['key'] for r in v]
        guard(keys==sorted(set(keys)) and v)
        ids.append({r['key']:r['p'] for r in v if r['accepted']})
        describe(v,t,d['visits'][str(w)])
        match(volumes(v,reps if w==1 else 0),d['measurements'][str(w)])
    entry=d['entry']
    guard(set(entry)=={'groups','descriptors'} and set(entry['groups'])=={'sex','race','age_group'})
    for field,groups in entry['groups'].items():
        guard(set(groups)=={r[field] for r in first})
        for k,record in groups.items():
            describe([r for r in first if r[field]==k],t,record)
    ok=[r for r in first if r['accepted'] and r['education'] is not None and r['sex'] in ('f','m')]
    regression(entry['descriptors'],covariates(ok),[r['p'] for r in ok],CONFOUNDERS)
    for name,limited,lag in [('principal',True,1.),('half_year',True,.5),('all_ages',False,1.)]:
        association(first,d[name],age=limited,lag=lag)
    association(waves[2],d['tau'],kind='tau')
    for w in [2,3]:
        association(waves[w],d['repeated'][str(w)])
        for group,limited in [('all',False),('matched',True)]:
            follow(first,waves[w],t,d['annual'][str(w)][group],limited,reps)
    all_three=set.intersection(*[set(x) for x in ids])
    match(dict(n=len(all_three),scores=[spread([q[i] for i in sorted(all_three)]) for q in ids]),
          d['complete'])
    return dict(records=sum(map(len,waves.values())),exposures=6,follow_up=4,
                measurements=len(waves)*len(REGIONS)*3,bootstrap_draws=reps)


def read_roster(folder):
    with (folder/'participants.tsv').open(encoding='utf-8',newline='') as stream:
        patients=list(csv.DictReader(stream,delimiter='\t'))
    table={r['participant_id']:r for r in patients}
    guard(len(table)==len(patients))
    return table


def rebuild(folder,table):
    """Map each (source number, wave) to the signed-off summary cells afresh."""
    import openpyxl
    guard(openpyxl.__version__=='3.1.5')
    lookup={int(k[4:]):k for k in table}
    guard(len(lookup)==len(table))
    links={}
    for name,prefix,flag,waves,exposure,gap in [
        ('structural','SubcorticalVolume-W','SubVolumes',(1,2,3),None,None),
        ('amyloid','Wave','Amyloid',(1,2,3),'GlobalSUVR','MRItoAmyloid'),
        ('tau','wave','Tau',(2,3),'TemporalMetaSUVR','MRItoTau')]:
        book=openpyxl.load_workbook(folder/'measures'/(name+'.xlsx'),
                                   read_only=True,keep_links=False,data_only=True)
        try:
            for w in waves:
                rows=book[prefix+str(w)].values
                headers=tuple(next(rows))
                seen=set()
                for row in rows:
                    if all(x in (None,'') for x in row):
                        continue
                    def field(k):
                        guard(headers.count(k)==1)
                        return row[headers.index(k)]
                    value=field('S#')
                    guard(type(value) is int and value in lookup and value not in seen
                          and field('Wave')==w and field(flag) in (1,2,3))
                    seen.add(value)
                    key=lookup[value]
                    if field(flag)!=1 or table[key][f'AgeMRI_W{w}']=='n/a':
                        continue
                    if exposure is None:
                        result={region:[float(field(h+region+'Vol')) for h in ('Lh','Rh')]
                                for region in REGIONS}
                        guard(all(isfinite(v) and v>=0 for pair in result.values() for v in pair))
                    else:
                        years=abs(float(field(gap)))
                        guard(isfinite(years))
                        if years>1.:
                            continue
                        result=dict(value=float(field(exposure)),years=years)
                        guard(isfinite(result['value']) and result['value']>0)
                    links.setdefault(f'{key}/{w}',{})[name]=result
        finally:
            book.close()
    return links


def ledger(root):
    """Require all MRI scores, the linked report, and pinned code before any join."""
    home=root/'dallas'
    out=root/'dallas-scores'
    gate=out/'finished.json'
    report=out/'summary.json'
    guard(gate.exists() and report.exists() and not out.is_symlink() and not home.is_symlink())
    proof=read(gate)
    doc=read(report)
    state=read(out/'method.json')
    used=doc['proof']
    guard(doc['version']==state['version']=='WHV-D1')
    guard(digest(out/'method.json')==proof['proof'] and len(proof['hashes'])==957)
    guard(used['method']==digest(HERE/'dallas_report.py') and used['stamp']==digest(gate)
          and used['link']==digest(home/'linked.json')==(home/'linked.sha256').read_text().strip())
    for stem in ('stats','tables','score','audit','fetch'):
        mod='dallas_'+stem
        guard(used['cortex.study.'+mod]==digest(HERE/(mod+'.py')))
    guard(state['audit']==digest(home/'audit.json') and
          state['lock']==digest(root/'run/lock.json') and state['code']==used['cortex.study.dallas_score'])
    guard(digest(home/'inventory.json')==read(home/'audit.json')['inventory'])
    for f,h in HASHES.items():
        guard(digest(home/f)==h)
    return dict(summary=digest(report),seal=digest(gate),verification=digest(Path(__file__)),
                source=used['link'],lock=state['lock'],audit=state['audit'])


def inputs(root):
    home=root/'dallas'
    out=root/'dallas-scores'
    receipt=ledger(root)
    manifest=read(home/'inventory.json')['scans']
    proof=read(out/'finished.json')
    table=read_roster(home)
    guard(len(table)==464)
    scans=read(home/'audit.json')['scans']
    index={}
    # Rebuild the correspondence by file digest, independent of scan ordering.
    for i,h in enumerate(proof['hashes']):
        path=out/f'{i:04}.json'
        guard(digest(path)==h)
        score=read(path)
        guard(score['proof']==proof['proof'] and score['digest'] not in index)
        index[score['digest']]=score
    raw={s['digest']:s for s in scans}
    guard(set(raw)==set(index) and len(raw)==len(scans)==len(manifest)==957)
    visits={}
    for row in manifest:
        h=row['digest']
        k=(row['participant'],row['wave'])
        guard(k not in visits and h in index and raw[h]['file']==row['file'])
        score=index.pop(h)
        guard(type(score['accepted']) is bool)
        if score['accepted']:
            c=score['coverage']
            guard(0<=score['p']<=1 and 0<=score['parity']<=1.e-6 and c['brain']==c['covered']>0
                  and c['acquired']==raw[h]['planes']==c['brain']+c['background']
                  and set(score['fractions'])==set(BRAIN) and set(score['regions'])==set(REGIONS))
        else:
            guard('p' not in score and score['failure'])
        visits[k]=score
    guard(not index)
    visits_expected={(p,w) for p,v in table.items() for w in SIZES if v[f'AgeMRI_W{w}']!='n/a'}
    guard(set(visits)==visits_expected)
    links=rebuild(home,table)
    guard(links==read(home/'linked.json')['values'])
    expected={'structural':(464,295,190),'amyloid':(276,167,56),'tau':(0,32,0)}
    for field,counts in expected.items():
        guard(tuple(sum(field in values and key.endswith('/'+str(w)) for key,values in links.items())
                    for w in (1,2,3))==counts)
    waves={}
    for w,n in SIZES.items():
        records=[]
        for k in sorted(table):
            if (k,w) not in visits:
                continue
            person=table[k]
            age=int(person[f'AgeMRI_W{w}'])
            years=0. if w==1 else float(person[f'MRIW1toW{w}'])
            guard(abs(age-years-int(person['AgeMRI_W1']))<=1.05)
            edu=person['EduYrsEstCap']
            measures=links.pop(f'{k}/{w}',{})
            records.append(dict(visits[k,w],measures=measures,age=age,elapsed=years,key=k,
                                sex=person['Sex'],race=person['Race'],ethnicity=person['Ethnicity'],
                                education=float(edu) if edu!='n/a' else None,
                                age_group='70up' if age>=70 else '56to69' if age>=56 else 'under56'))
        guard(len(records)==n)
        waves[w]=records
    lock=read(root/'run/lock.json')
    guard(lock['candidate']=='E' and not links)
    return receipt,waves,lock['arms']['E']['calibration']['threshold'],read(out/'summary.json')['summary']


def run(root):
    os.umask(0o077)
    guard(root.is_dir() and not root.is_symlink() and not root.resolve().is_relative_to(HERE.parents[1]))
    stamp,waves,cutoff,summary=inputs(root)
    result=verify(waves,cutoff,summary)
    first=summary['principal']
    guard(first['n']+first['excluded'].get('unscored',0)==207 and ledger(root)==stamp)
    item=dict(verified=result,method=stamp)
    path=root/'dallas-scores/recheck.json'
    guard(not path.is_symlink())
    if not path.exists():
        temp=path.with_suffix('.new')
        with temp.open('x') as stream:
            json.dump(item,stream,sort_keys=True,indent=2,allow_nan=False)
            stream.write('\n')
        temp.replace(path)
    guard(read(path)==item)
    print('Checked visit assignments and summary arithmetic',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
