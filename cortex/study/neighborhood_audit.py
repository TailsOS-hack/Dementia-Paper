"""WHV-L13 second route through inference, context, signed fields and conditional estimates."""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import torch

from cortex.study import (center_audit as audit, center_capture as cache,
                          extension_audit as stats, neighborhood_report as study,
                          neighborhood_lock as lock, center_train as source)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


DIFF=('Near-Set','Near-Labels','Near-J','Near-E','Set-J','Labels-J')
SHIFTS=('Near-Set','Near-Labels')
MODELS=('Near','Set','Labels')
ARMS=(*MODELS,'E','J')
TREATMENTS=('axes','low','high','support')
TOL=1.e-6


def values(parts,reference):
    if not parts:
        require(set(reference)=={'T_all'}, 'Failure check')
        return {}
    require(set(parts)==set(MODELS) and len(reference['J'])==1 and len(reference['E'])==3,
            'Wrong models in combined score')
    result={'J':reference['J'],'E':reference['E']}
    for k in MODELS:
        require(len(parts[k])==3 and np.isfinite(parts[k]).all(), 'Expected three finite corrections')
        result[k]=[reference['J'][0]+math.fsum(parts[k])/3]
    return result


def assignments(rows,record,whole,cuts):
    require(len(rows)==len(record['corrections'])==len(record['scores'])==len(whole)
            and set(cuts)=={'3','5','6','7'}, 'Wrong record count or calibration folds')
    groups=[audit.BITS[r['origin']['center']] for r in rows]
    for i,(r,bit) in enumerate(zip(rows,groups,strict=True)):
        local=record['corrections'][i]
        scores=record['scores'][i]
        require(r['i']==i and set(local)==set(scores)==set(whole[i])==
                {str(m) for m in range(1,8) if (m & bit)==0}, 'Ineligible group assignment')
        for key in scores:
            require(bool(local[key])==r['accepted'] and
                    values(local[key],whole[i][key])==scores[key], 'Altered score or coverage')
    count=0
    for key,payload in cuts.items():
        m=int(key)
        source=[[i,m-bit] for i,bit in enumerate(groups) if bit&m]
        require(payload['mask']==m and source==payload['source'] and set(payload['models'])==set(ARMS),
                'Invalid inner membership')
        for arm in ARMS:
            q=payload['models'][arm]
            observations=[audit.scores(record['scores'][i][str(b)].get(arm),q) for i,b in source]
            labels=[rows[i]['origin']['y'] for i,_ in source]
            present=[(z,y) for (z,p),y in zip(observations,labels,strict=True) if math.isfinite(z)]
            available=len(present)
            require((q['n'],q['ad'],q['available'],q['positive_available'])==
                    (len(labels),sum(labels),available,sum(y for _,y in present)), 'Changed coverage')
            require((q['threshold'],q['balanced'])==audit.operating(labels,[p for z,p in observations]),
                    'Cutoff does not maximize the specified objective')
            if q['slope'] is not None:
                z,y=zip(*present,strict=True)
                audit.certificate(z,y,q['slope'],q['offset'])
                require(q['failure']==(None if q['threshold'] is not None else 'infeasible threshold'),
                        'Missing cutoff not identified')
            else:
                require(q['offset'] is None and q['failure'] in
                        ('calibration failed','insufficient variation or classes'),
                        'Invalid calibration failure')
            count+=1
    return count


def eight(source_grid):
    """Reconstruct the frozen double-precision order with explicit offsets.

    The inner reduction combines two neighboring columns first. Accumulate
    the four resulting pairs in row order. A single float32 rounding follows.
    """
    require(source_grid.shape==(10,64,64,64) and source_grid.dtype==np.float32
            and np.isfinite(source_grid).all(), 'Invalid independent integration input')
    total=np.zeros((10,32,32,32),dtype='d')
    for a,b in itertools.product(range(2),repeat=2):
        segment=source_grid[:,a::2,b::2,:]
        total+=np.add(segment[...,0::2],segment[...,1::2],dtype='d')
    return (total/8.).astype('f')


def integration(source_grid,frozen):
    """Require exact reconstruction. Retain the earlier serial check as a diagnostic."""
    observed=eight(source_grid)
    require(frozen.shape==observed.shape and frozen.dtype==observed.dtype
            and np.array_equal(frozen,observed), 'Independent integration mismatch')
    serial=np.zeros_like(observed,dtype='d')
    for a,b,c in itertools.product(range(2),repeat=3):
        serial+=source_grid[:,a::2,b::2,c::2]
    older=(serial/8.).astype('f')
    changed=np.argwhere(older!=observed)
    peak=0.
    adjacent=0
    for key in changed:
        k,x,y,z=map(int,key)
        u=older[k,x,y,z]
        v=observed[k,x,y,z]
        peak=max(peak,abs(float(u)-float(v)))
        adjacent+=int(np.nextafter(u,v)==v)
        # Independently bound summation error for the eight exact binary32
        # inputs. The final binary32 conversion adds at most half a spacing.
        values=source_grid[k,2*x:2*x+2,2*y:2*y+2,2*z:2*z+2].ravel().tolist()
        center=math.fsum(values)/8.
        bound=8*np.finfo(float).eps*(math.fsum(map(abs,values))/8.)
        for w in (u,v):
            require(abs(float(w)-center)<=bound+abs(float(np.spacing(w)))/2.,
                    'Unexplained summation discrepancy')
    return observed,dict(cells=observed.size,serial_different=len(changed),
                         adjacent=adjacent,maximum=peak)


def roundoff_summary(checks):
    return dict(scans=len(checks),cells=sum(d['cells'] for d in checks),
                serial_different=sum(d['serial_different'] for d in checks),
                adjacent=sum(d['adjacent'] for d in checks),
                scans_changed=sum(d['serial_different']>0 for d in checks),
                maximum=max(d['maximum'] for d in checks))


def inputs(g,kind):
    """Use explicit neighbors instead of separable convolutions."""
    require(g.shape==(10,32,32,32) and g.dtype==np.float32 and kind in MODELS,
            'Unexpected image input')
    a=np.moveaxis(g.astype('d'),0,3)
    x=a.reshape(-1,10)
    if kind=='Set':
        s=(x.sum(0)-x)/32767
        q=((x*x).sum(0)-x*x)/32767
    else:
        padded=np.pad(a,((1,1),(1,1),(1,1),(0,0)))
        s,q=np.zeros_like(a),np.zeros_like(a)
        for i,j,k in itertools.product(range(3),repeat=3):
            if (i,j,k)==(1,1,1):
                continue
            piece=padded[i:i+32,j:j+32,k:k+32]
            s+=piece
            q+=piece*piece
        s,q=s.reshape(-1,10)/26,q.reshape(-1,10)/26
    vector=np.column_stack((x,s,q))
    if kind=='Labels':
        vector[:,::10]=0.
    weights=x[:,1:].copy()
    for j in range(9):
        mass=weights[:,j].sum()
        if mass:
            weights[:,j]/=mass
    return tuple(torch.from_numpy(z.astype('f').astype('d')) for z in (vector,weights))


@torch.no_grad()
def direct(pair,state):
    """Manual population variance, centering and scaling, then region-by-cell sums."""
    x,p=pair
    def layer(v,key):
        return v @ state[key+'.weight'].T+state[key+'.bias']
    def swish(v):
        return v*torch.sigmoid(v)
    w=layer(x,'point.0')
    a=w-w.mean(1,keepdim=True)
    u=a/torch.sqrt((a*a).mean(1,keepdim=True)+.00001)
    b=swish(u*state['point.1.weight']+state['point.1.bias'])
    c=swish(layer(b,'point.3'))
    matrix=state['head.weight'].reshape(9,8)
    field=((c @ matrix.T)*p).sum(1)
    bias=state['head.bias'].item()
    score=field.sum().item()+bias
    require(math.isfinite(score) and torch.isfinite(field).all().item(),'Nonfinite reconstruction')
    return score,field.numpy().reshape(32,32,32),bias


def variants(x,i):
    """Recreate each edit with a different index expression and verify occupied support."""
    rng=np.random.default_rng([691313,i])
    flat=x.reshape(10,-1)
    mask=flat[1]>0
    occupied=np.flatnonzero(mask)
    moved=flat.copy()
    moved[:,mask]=flat[:,rng.permutation(occupied)]
    all_cells=flat.take(rng.permutation(32**3),axis=1).reshape(x.shape)
    result={'support':moved.reshape(x.shape),'all':all_cells,
            'axes':np.moveaxis(np.flip(x,axis=(2,3)),3,1).copy()}
    for name,m in [('low',.85),('high',1.15)]:
        v=x.copy()
        v[0]=np.multiply(x[0],np.float32(m))
        result[name]=v
    return result


def verify_frame(grid,old):
    old=np.asarray(old,dtype='d')
    require(grid.shape==old.shape==(4,4) and np.array_equal(grid[3],old[3]),
            'Invalid frame dimensions')
    points=np.vstack((np.indices((32,)*3).reshape(3,-1),np.ones(32**3)))
    q=points*2
    q[3]=1
    corners=[]
    for offset in itertools.product(range(2),repeat=3):
        corners.append(np.einsum('ab,bc->ac',old,q+np.array([*offset,0])[:,None],optimize=False))
    require(np.allclose(np.einsum('ab,bc->ac',grid,points,optimize=False),
                        np.mean(corners,axis=0),rtol=0.,atol=1.e-10),
            'Wrong physical field placement')


def close(a,b,tolerance=1.e-10):
    require(np.allclose(a,b,atol=tolerance,rtol=0.), 'Independent output differs')


def verify_probe(path,i,params,grid,row,raw,src,receipt):
    archive=path/f'{i:03}.npz'
    log=path/f'{i:03}.json'
    require(not archive.is_symlink() and not log.is_symlink() and digest(log)==receipt,
            'Changed probe receipt')
    meta=read(log)
    require(meta['file']==digest(archive) and meta['i']==i and set(meta['arms'])==set(MODELS),
            'Changed probe results')
    with np.load(archive,allow_pickle=False) as f:
        fields=f['fields']
        verify_frame(f['grid'],row['grid'])
        require(fields.shape==(3,32,32,32) and np.isfinite(fields).all(), 'Bad spatial outputs')
    outer=str(7-audit.BITS[row['origin']['center']])
    alternatives=variants(grid,i)
    for j,k in enumerate(MODELS):
        reference=meta['arms'][k]
        score=raw[outer][k][0]
        offset=raw[outer]['J'][0]
        require(reference['members']==src[outer][k] and reference['original']==score
                and reference['baseline']==offset and set(reference['errors'])==
                {'field','combined','reconstruction','gradient'} and all(0<=v<1.e-10
                for v in reference['errors'].values()),'Inconsistent logit and map')
        features=inputs(grid,k)
        # Verify both the outer predictions and the individual inner calibration fits.
        for key in raw:
            members=[direct(features,state) for state in params[key][k]]
            close([z[0] for z in members],src[key][k],TOL)
            if key==outer:
                a=sum(z[1] for z in members)/3
                c=math.fsum(z[2] for z in members)/3
                close(c,reference['intercept'])
                close(a,fields[j],1.e-7)
                close(offset+c+fields[j].sum(),score)
                close([fields[j].sum(),np.clip(fields[j],0,None).sum(),
                       np.clip(fields[j],None,0).sum()],
                      [reference[name] for name in ('net','positive','negative')])
        changes=reference['changes']
        expected=(*TREATMENTS,'all') if k=='Set' else TREATMENTS
        require(set(changes)==set(expected), 'Missing falsification experiment')
        for name in expected:
            record=changes[name]
            edited=inputs(alternatives[name],k)
            actual=[direct(edited,state)[0] for state in params[outer][k]]
            close(actual,record['members'],TOL)
            z=offset+math.fsum(record['members'])/3
            gap=z-score
            worst=max(abs(a-b) for a,b in zip(src[outer][k],record['members'],strict=True))
            require(z==record['score'] and gap==record['change'] and abs(gap)==record['absolute']
                    and worst==record['worst'] and record['flip']==((z>=0)!=(score>=0)),
                    'Incorrect falsification measurements')
            if name=='axes' or (k=='Set' and name in ('support','all')):
                require(worst<=TOL,'Invariance tolerance exceeded')
            if k=='Labels' and name in ('low','high'):
                require(worst==0. and gap==0., 'Label leakage through direct signal')
    return meta


def grand(grouped,groups):
    names=grouped[groups[0]]
    return {name:{k:sum(grouped[g][name][k] for g in groups)/len(groups) for k in values}
            for name,values in names.items()}


def metrics(rows,raw,cuts,receipts,output,reps):
    allstats,shifts={},{}
    verified=0
    for j,g in enumerate(audit.GROUPS):
        bit=str(7-audit.BITS[g])
        ids=[i for i,r in enumerate(rows) if r['origin']['center']==g]
        ok=np.array([rows[i]['accepted'] for i in ids],bool)
        y=np.array([rows[i]['origin']['y'] for i in ids],int)
        age=np.array([rows[i]['origin']['age'] for i in ids],float)
        w=audit.weights(y,85791+j,reps)
        a,b=output['results'][g],output['changes'][g]
        require(a['ad']==y.sum() and a['cn']==len(y)-y.sum() and a['people']==len(ids)
                and all((receipts[i] is not None)==bool(m) for m,i in zip(ok,ids,strict=True)),
                'Wrong assessment roster')
        body,placement={},{}
        for k in ARMS:
            recipe=cuts[bit]['models'][k]
            z,p=np.array([audit.scores(raw[i][bit].get(k),recipe) for i in ids]).T
            detail=a['detail'][k]
            body[k]=audit.metrics(y,age,w,z,p,recipe,detail)
            body[k]['joint'],counts=audit.ranks(y,age,np.where(ok,z,np.nan),w,False)
            require(detail['joint_pairs']==counts, 'Incorrect common pair count')
            for cutoff in ('threshold','balanced','zero'):
                if detail[cutoff] is not None:
                    row=detail[cutoff]
                    require(row['collapsed']==(min(row['positive'],row['negative'])==0),
                            'Incorrect collapse flag')
        for k in MODELS:
            items=[receipts[i]['arms'][k] for m,i in zip(ok,ids,strict=True) if m]
            q=b['counts'][k]
            require(q['valid']==len(items) and
                    q['errors']=={key:max(v['errors'][key] for v in items)
                                  for key in ('field','gradient','reconstruction','combined')},
                    'Incorrect spatial checks')
            def measure(values):
                numeric=np.array(values,dtype='d')
                return audit.quotient(np.sum(numeric[:,None]*w[ok],axis=0),w[ok].sum(0))
            placement[k]=dict(magnitude=measure([abs(v['original']-v['baseline']) for v in items]),
                              net=measure([v['net'] for v in items]))
            for key in (*TREATMENTS,'all') if k=='Set' else TREATMENTS:
                rows_=[v['changes'][key] for v in items]
                require(q[key]==dict(crossed=sum(int(r['flip']) for r in rows_),
                        peak=max(r['absolute'] for r in rows_),worst=max(r['worst'] for r in rows_)),
                        'Incorrect challenge totals')
                if key!='all':
                    placement[k][key]=measure([r['absolute'] for r in rows_])
                    placement[k][key+'_signed']=measure([r['change'] for r in rows_])
                    placement[k][key+'_crossings']=measure([r['flip'] for r in rows_])
        allstats[g],shifts[g]=body,placement
        verified+=stats.intervals(body,a,DIFF)
        verified+=stats.intervals(placement,b,SHIFTS)
    for key,names in [('overall',audit.GROUPS),('brainlat',audit.GROUPS[1:])]:
        verified+=stats.intervals(grand(allstats,names),output['results'][key],DIFF)
    verified+=stats.intervals(grand(shifts,audit.GROUPS),output['changes']['overall'],SHIFTS)
    return verified


def gates(s):
    votes=[]
    def ranking(r,k):
        return r['results']['overall']['contrasts'][k]['joint']
    for name in ('first','second'):
        r=s[name]
        outcome=s['criteria'][name]
        d=[r['results'][g]['detail'] for g in audit.GROUPS]
        flags={'both_classes':all(min(x['Near']['zero'][key] for key in
                          ('positive','negative'))>0 for x in d),
               'coverage':all(x['Near']['raw_scored']==x['J']['raw_scored'] for x in d)}
        for label,k in [('over_set',DIFF[0]),('over_offset',DIFF[2])]:
            v=ranking(r,k)
            flags[label]=v['valid']==v['total'] and v['ci'] is not None and v['ci'][0]>0
        require(outcome==flags,'Research criteria changed')
        votes.append(all(flags.values()))
    def sign(x):
        return (x>0)-(x<0)
    slopes=[(ranking(s['first'],k)['estimate'],ranking(s['second'],k)['estimate']) for k in DIFF[:3]]
    same=all(a is not None and b is not None and sign(a)==sign(b) for a,b in slopes)
    check=s['criteria']
    require(check['directions']==same and check['ranking_and_support']==(all(votes) and same)
            and check['technical_comparison_required']
            and not check['external_validation'] and not check['replace_application'],
            'Invalid application or follow-up claim')


def check(root):
    torch.set_num_threads(2)
    out=root/study.FOLDER
    path=out/'summary.json'
    identifier=digest(path)
    record=read(path)
    stamp=record['method']
    require(study.version(root)==stamp==read(out/'method.json') and stamp['draws']==10000,
            'Method changed before audit')
    count=rules=verified=0
    roundoff=[]
    for repeat,name in enumerate(('first','second')):
        item=record[name]
        fitted,old=lock.destinations(root,bool(repeat))
        frozen,proof,rows,x,raw=lock.verify(root,bool(repeat))
        prior=read(old/'omitted.json')
        rules+=assignments(rows,raw,prior,frozen['calibrations'])
        require(len(rows)==len(item['cases']) and sum(r['accepted'] for r in rows)==item['fields'],
                'Coverage flow changed')
        data=out/name
        params={str(m):{k:[net.state_dict() for net in lock.members(fitted,proof,m,k)]
                        for k in MODELS} for m in range(1,7)}
        cases=[]
        checks=[]
        for i,(r,token) in enumerate(zip(rows,item['cases'],strict=True)):
            require((token is not None)==r['accepted'], 'Unexpected spatial receipt')
            if token is not None:
                g,diagnostic=integration(source.tensor(root,r),x[i])
                checks.append(diagnostic)
                one=verify_probe(data,i,params,g,r,raw['scores'][i],raw['corrections'][i],token)
                cases.append(one)
                count+=1
            else:
                require(not (data/f'{i:03}.json').exists() and not (data/f'{i:03}.npz').exists(),
                        'Unexpected local field after rejection')
                cases.append(None)
            if (i+1)%20==0:
                print('L13 · independent inference',name,i+1,'of',len(rows),flush=True)
        roundoff.append(roundoff_summary(checks))
        verified+=metrics(rows,raw['scores'],frozen['calibrations'],cases,item,stamp['draws'])
    require(roundoff[0]==roundoff[1], 'Input reconstruction differed across runs')
    gates(record)
    require(digest(path)==identifier and study.version(root)==stamp, 'Study changed during recalculation')
    # 3 conditions x 3 source-excluding fits x 3 seeds, then 13 changes x 3 seeds per scan.
    report=dict(input=identifier,roundoff=roundoff[0],verifier=digest(Path(__file__)),estimates=verified,calibrations=rules,
                signed_fields=count*3,perturbations=count*13,forward_passes=count*(27+39),
                recalculation=digest(Path(audit.__file__)),intervals=digest(Path(stats.__file__)))
    cache.store(out/'recheck.json',report)
    print('L13 · verified',report['forward_passes'],'network outputs and',verified,'summaries')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    check(cli.parse_args().root)
