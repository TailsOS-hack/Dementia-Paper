"""WHV-L11 second route through inference, maps, placement and conditional estimates."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cortex.study import (center_audit as audit, center_capture as cache,
                          extension_audit as stats, temporal_report as study,
                          temporal_lock as lock, temporal_cells as cells)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


DIFF = ('FullFine-FullCoarse','FullFine-V','FullCoarse-V',
        'Fine-Coarse','FullFine-Fine','FullCoarse-Coarse')
ARMS = ('Fine','Coarse','FullFine','FullCoarse','V')
OFFSETS = ((-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1))


def values(part,whole):
    """Infer the allowed set from the two records without calling L11 combination."""
    present = {'V':whole} if whole is not None else {}
    if part:
        require(whole is not None and len(whole)==3 and set(part)=={'Fine','Coarse'},
                'Missing branch')
        global_score = float(torch.tensor(whole,dtype=torch.float32).reshape(3,1).mean(0).item())
        for k in ('Fine','Coarse'):
            require(len(part[k])==3 and np.isfinite(part[k]).all(), 'Invalid regional seeds')
            local = math.fsum(part[k])/3.
            present[k]=[local]
            present['Full'+k]=[(global_score+local)/2.]
    return present


def assignments(rows,record,whole,cuts):
    require(len(rows)==len(record['local'])==len(record['scores'])==len(whole)
            and set(cuts)=={'3','5','6','7'}, 'Wrong record count or calibration folds')
    groups=[audit.BITS[r['origin']['center']] for r in rows]
    for i,(r,bit) in enumerate(zip(rows,groups,strict=True)):
        local=record['local'][i]
        scores=record['scores'][i]
        require(r['i']==i and set(local)==set(scores)==set(whole[i])==
                {str(m) for m in range(1,8) if (m & bit)==0}, 'Ineligible group assignment')
        for key in scores:
            require(bool(local[key])==r['accepted'] and
                    values(local[key],whole[i][key].get('V'))==scores[key], 'Altered score or coverage')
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


def independent_input(x,kind):
    source=x.astype('f')*.125
    if kind=='Fine':
        return source
    require(kind=='Coarse','Bad comparison')
    z=source.reshape(2,8,6,4,8,4,6,4).mean((3,5,7),keepdims=True)
    return np.broadcast_to(z,(2,8,6,4,8,4,6,4)).reshape(source.shape).copy()


@torch.no_grad()
def direct(array,weights,offset,field=False):
    """Rebuild convolutions without using the training module's forward or readout."""
    u,v,w=offset
    inp=np.pad(array,((0,0),(0,0),(1,1),(1,1),(1,1)))
    x=inp[:,:,1-u:25-u,1-v:33-v,1-w:25-w]
    a=torch.from_numpy(np.ascontiguousarray(x))
    for j,step in ((0,2),(3,2),(6,1)):
        a=F.conv3d(a,weights[f'encoder.{j}.weight'],stride=step,padding=1)
        a=F.group_norm(a,4,weights[f'encoder.{j+1}.weight'],weights[f'encoder.{j+1}.bias'])
        a=F.silu(a)
    top=a[None].mean((1,3,4,5))
    slope=weights['readout.weight']
    bias=weights['readout.bias']
    value=F.linear(top,slope,bias).item()
    if not field:
        return value
    # 2 hemisphere boxes * 6*8*6 positions * 3 seeds * 2 scoring paths.
    terms=np.einsum('cs,usijk->uijk',slope.numpy().astype('d'),a.numpy().astype('d'))/3456
    terms[1]=terms[1,:,:,::-1].copy()
    return value,terms,bias.item()/6.


def verify_probe(path,i,params,x,region,scores,src,receipt):
    case=read(path/f'{i:03}.json')
    loc=path/f'{i:03}.npz'
    require(case['i']==i==region['i'] and digest(path/f'{i:03}.json')==receipt
            and digest(loc)==case['file'] and set(case['arms'])=={'Fine','Coarse'},
            'Local explanation identity changed')
    with np.load(loc,allow_pickle=False) as z:
        actual,mapping=z['fields'],z['grid']
        require(actual.shape==(2,2,6,8,6) and mapping.shape==(2,4,4)
                and np.isfinite(actual).all(), 'Invalid saved field')
    for j,side in enumerate(region['sides']):
        a=np.diag([8.,8.,8.,1.])
        a[:3,3]=np.array(side['center'])-[20.5,28.5,20.5]
        require(np.array_equal(a,mapping[j]),'Local field center moved')
    for position,k in enumerate(('Fine','Coarse')):
        result=case['arms'][k]
        input_grid=independent_input(x,k)
        state=params[k]
        raw=scores['Full'+k][0]
        require(result['original']==raw and result['local']==src[k] and len(state)==3,
                'Unverified component score')
        logit,arr,bias=zip(*(direct(input_grid,t,(0,0,0),True) for t in state),strict=True)
        require(list(logit)==src[k], 'Independent CPU model mismatch')
        field=np.sum(arr,axis=0)
        require(np.allclose(field,actual[position],rtol=0,atol=2e-12), 'Signed coefficient disagreement')
        component=float(torch.tensor(scores['V'],dtype=torch.float32).mean().item())/2
        audit.equal(result['whole'],component)
        audit.equal(result['bias'],math.fsum(bias))
        for left,right in zip(result['signed'],field.sum(axis=(1,2,3)),strict=True):
            audit.equal(left,right)
        err=result['errors']
        require(0<=err['gradient']<=1.e-8 and 0<=err['field']<=1.e-7 and
                0<=err['logit']<=2.e-5 and 0<=err['combined']<=2.e-5, 'Reconstruction error')
        audit.equal(abs(float(field.sum())+component+math.fsum(bias)-raw),err['combined'])
        scores_moved=[]
        for delta,obs in zip(OFFSETS,result['shifts'],strict=True):
            z=[direct(input_grid,t,delta) for t in state]
            moved=component+(math.fsum(z)/3.)/2.
            require(obs['offset']==list(delta) and z==obs['members'] and moved==obs['combined'],
                    'Changed displacement score')
            scores_moved.append(moved)
        audit.equal(max(abs(q-raw) for q in scores_moved),result['largest'])
        require(result['flip']==(min([raw]+scores_moved)<0<=max([raw]+scores_moved)),
                'Incorrect shift crossing')
    return case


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
        a,b=output['results'][g],output['placement'][g]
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
        for k in ('Fine','Coarse'):
            items=[receipts[i]['arms'][k] for m,i in zip(ok,ids,strict=True) if m]
            q=b['counts'][k]
            require(q['valid']==len(items) and q['crossed']==sum(t['flip'] for t in items)
                    and q['peak']==max(t['largest'] for t in items)
                    and q['errors']=={key:max(v['errors'][key] for v in items)
                                     for key in ('field','gradient','logit','combined')},
                    'Changed displacement counts')
            placement[k]={}
            for name,source in [('worst','largest'),('flips','flip')]:
                numer=sum(v[source]*row for v,row in zip(items,w[ok],strict=True))
                placement[k][name]=audit.quotient(numer,w[ok].sum(0))
        allstats[g],shifts[g]=body,placement
        verified+=stats.intervals(body,a,DIFF)
        verified+=stats.intervals(placement,b,['Fine-Coarse'])
    for key,names in [('overall',audit.GROUPS),('brainlat',audit.GROUPS[1:])]:
        verified+=stats.intervals(grand(allstats,names),output['results'][key],DIFF)
    verified+=stats.intervals(grand(shifts,audit.GROUPS),output['placement']['overall'],['Fine-Coarse'])
    return verified

def gates(s):
    votes=[]
    def ranking(r,k):
        return r['results']['overall']['contrasts'][k]['joint']
    for name in ('first','second'):
        r=s[name]
        outcome=s['criteria'][name]
        d=[r['results'][g]['detail'] for g in audit.GROUPS]
        flags={'both_classes':all(min(x['FullFine']['zero'][key] for key in
                          ('positive','negative'))>0 for x in d),
               'coverage':all(x['FullFine']['raw_scored']==x['V']['raw_scored'] for x in d)}
        change=r['placement']['overall']['contrasts']['Fine-Coarse']['worst']['estimate']
        flags['placement']=change is not None and change<=0
        for label,k in [('over_coarse',DIFF[0]),('over_whole',DIFF[1])]:
            v=ranking(r,k)
            flags[label]=v['valid']==v['total'] and v['ci'] is not None and v['ci'][0]>0
        require(outcome==flags,'Research criteria changed')
        votes.append(all(flags.values()))
    def sign(x):
        return (x>0)-(x<0)
    slopes=[(ranking(s['first'],k)['estimate'],ranking(s['second'],k)['estimate']) for k in DIFF[:3]]
    same=all(a is not None and b is not None and sign(a)==sign(b) for a,b in slopes)
    check=s['criteria']
    require(check['directions']==same and check['follow_up']==(all(votes) and same)
            and not check['external_validation'] and not check['replace_application'],
            'Invalid application or follow-up claim')


def check(root):
    torch.set_num_threads(2)
    out=root/study.FOLDER
    path=out/'summary.json'
    source=digest(path)
    record=read(path)
    stamp=record['method']
    require(study.version(root)==stamp==read(out/'method.json') and stamp['draws']==10000,
            'Method changed before audit')
    ledger=read(root/lock.inputs.FOLDER/'index.json')['records']
    count=rules=verified=0
    for repeat,name in enumerate(('first','second')):
        item=record[name]
        fitted,old=lock.destinations(root,bool(repeat))
        frozen,proof,rows,x,raw=lock.verify(root,bool(repeat))
        prior=read(old/'omitted.json')
        rules+=assignments(rows,raw,prior,frozen['calibrations'])
        require(len(rows)==len(item['cases'])==len(ledger) and
                sum(r['accepted'] for r in rows)==item['fields'], 'Coverage flow changed')
        data=out/name
        params={}
        for g in audit.GROUPS:
            mask=7-audit.BITS[g]
            params[g]={k:[m.state_dict() for m in lock.members(fitted,proof,mask,k)]
                         for k in ('Fine','Coarse')}
        cases=[]
        for i,(r,token) in enumerate(zip(rows,item['cases'],strict=True)):
            require((token is not None)==r['accepted'], 'Unexpected spatial receipt')
            if token is not None:
                g=r['origin']['center']
                key=str(7-audit.BITS[g])
                one=verify_probe(data,i,params[g],x[i],ledger[i],raw['scores'][i][key],
                                 raw['local'][i][key],token)
                cases.append(one)
                count+=1
            else:
                require(not (data/f'{i:03}.json').exists() and not (data/f'{i:03}.npz').exists(),
                        'Unexpected local field after rejection')
                cases.append(None)
            if (i+1)%20==0:
                print('L11 · second inference',name,i+1,'of',len(rows),flush=True)
        verified+=metrics(rows,raw['scores'],frozen['calibrations'],cases,item,stamp['draws'])
    gates(record)
    require(digest(path)==source and study.version(root)==stamp, 'Study changed during recalculation')
    report=dict(input=source,verifier=digest(Path(__file__)),estimates=verified,calibrations=rules,
                signed_fields=count*2,placements=count*12,forward_passes=count*42,
                recalculation=digest(Path(audit.__file__)),intervals=digest(Path(stats.__file__)))
    cache.store(out/'recheck.json',report)
    print('L11 · verified',report['forward_passes'],'network outputs and',verified,'summaries')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    check(cli.parse_args().root)
