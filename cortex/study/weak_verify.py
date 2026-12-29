"""Recheck L1S counts and selected finite differences using functional operators."""
from __future__ import annotations

import argparse
from pathlib import Path
import math

import numpy as np
import torch
from torch.nn import functional as F

from cortex.study import weak_planes as study
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def head(x,state):
    """Frozen E forward function using raw parameters, with no fitted module call."""
    def layer(values,key):
        p='encoder.'+key
        y=F.conv3d(values,state[p+'.0.weight'],padding=1)
        return F.silu(F.group_norm(y,4,state[p+'.1.weight'],state[p+'.1.bias']))
    v=layer(F.avg_pool3d(x,2),'body.1')
    v=layer(F.avg_pool3d(v,2),'body.3')
    v=layer(v,'body.4')
    v=v+layer(v,'refine')
    z=F.avg_pool3d(x[:,2:],4)/x[:,1:2].mean((2,3,4),keepdim=True).clamp_min(.01)
    u=torch.cat([v,z],1).mean((2,3,4))
    left=F.linear(u[:,:20],state['fc.weight'],state['fc.bias'])
    right=F.linear((u[:,20:]-state['centre'])/state['spread'],state['regional.weight'])
    return (left+right).flatten()


def forward(x,states,a,b):
    z=torch.stack([head(x,s) for s in states]).mean(0)
    return z,torch.sigmoid(a*z+b)


def groups(pixels,probability,logit):
    """Use scalar counts and explicit tie breaking, including unmatched targets."""
    require(len(pixels)==len(probability)==len(logit)>0,'Incomplete plane counts')
    counts={}
    for field,trace in [('score',probability),('raw',logit)]:
        tally=dict(active=0,zero=0,weak=0)
        for n,d in zip(pixels,trace,strict=True):
            require(type(n) is int and n>=0 and math.isfinite(d) and d>=0 and (n or d==0),
                    'Bad tissue trace')
            if n:
                tally['zero' if d==0 else 'weak' if d<=1e-12 else 'active']+=1
        counts[field]=tally
    pairs=[]
    for i,d in enumerate(probability):
        if pixels[i] and d<=1e-12:
            candidates=sorted((abs(v-pixels[i]),abs(j-i),j) for j,v in enumerate(pixels)
                              if probability[j]>1e-12)
            pairs.append([i,candidates[0][-1] if candidates else None])
    return counts,pairs


def matches(record,prior):
    trace=record['planes']
    n,d,g=[trace[k] for k in ('pixels','probability','logit')]
    counts,pairs=groups(n,d,g)
    target=[i for i,w in enumerate(n) if w]
    info=record['profile']
    require(target and len(n)==prior['axes'][0]['acquired'] and
            len(target)==prior['axes'][0]['brain']==info['tissue'] and
            all(info[k]==v for k,v in counts.items()) and pairs==record['comparison'],
            'Changed empirical response count or assignment')
    fixed=prior['results']['E'][0]
    require(counts['score']['active']==fixed['active'] and
            math.isclose(sum(d),fixed['total'],abs_tol=1.e-12,rel_tol=1.e-11),
            'Original stack activity changed')
    # Exact receipt comparison uses the producer's order of operations.
    # Reassociate independently for the residual, subject to its fixed bound.
    p,slope=record['score'],record['slope']
    factor=slope*p*(1-p)
    require(0<=p<=1 and math.isfinite(slope) and slope>0 and record['factor']==p*(1-p)*slope and
            max(abs(a-factor*b) for a,b in zip(d,g,strict=True))<=
            max(max(d),factor*max(g))*1.e-3+1.e-12,'Incorrect contribution of calibration')
    require(set(info['checks'])=={'signed','magnitude','grid'},'Missing numerical check')
    for v in info['checks'].values():
        require(0<=v['maximum']<=v['bound']==1.e-12+.001*v['scale'] and
                math.isfinite(v['scale']) and v['scale']>=0,'Invalid discrepancy')
    require(info['missing']==sum(j is None for _,j in pairs) and
            info['comparators']==len(set(j for _,j in pairs if j is not None)),
            'Unmatched response or repeated counterpart')
    keys={str(j) for pair in pairs for j in pair if j is not None}
    require(set(record['fields'])==keys,'Unreviewed directional test')
    for key,r in record['fields'].items():
        i=int(key)
        require(i==r['index'] and r['area']==n[i] and r['relative']==n[i]/max(n) and
                r['end']==(i in (target[0],target[-1])) and r['d_logit']==g[i] and r['d_score']==d[i],
                'Plane area or derivative mismatch')
    return len(keys)


def active_direction(p,foreground,index,derivative):
    """Select the sign using a separate computation of the adjoint on one plane."""
    a=np.nonzero(foreground[index])
    coord=np.column_stack((np.full(len(a[0]),index),*a))
    if p.axis:
        # Evaluate the separable product only at the required input locations.
        indices=np.empty_like(coord)
        for j,(ax,s) in enumerate(p.orientation):
            indices[:,int(ax)]=coord[:,j] if s>0 else foreground.shape[j]-1-coord[:,j]
        # Each interval is represented with sparse positive entries. Avoid
        # retaining a dense copy of all source coordinates or their products.
        rows=[mat.T.tocsr() for mat in p.matrices]
        values=[]
        for point in indices:
            slices=[slice(int(r.indptr[i]),int(r.indptr[i+1])) for i,r in zip(point,rows,strict=True)]
            loc=np.ix_(*(r.indices[j] for r,j in zip(rows,slices,strict=True)))
            x,y,z=[r.data[t].astype('d') for r,t in zip(rows,slices,strict=True)]
            require(len(x)*len(y)*len(z)>0,'Voxel omitted from integration')
            values.append(float(np.einsum('ijk,i,j,k->',derivative[loc].astype('d'),x,y,z)))
        weights=np.asarray(values)
    else:
        # Use the same summation order as physical resampling. A change
        # at a half-bin edge can move a voxel to the neighboring cell.
        center=np.einsum('ni,ji->nj',coord,p.mapping[:3,:3])+p.mapping[:3,3]
        weights=np.zeros(len(coord))
        for bit in range(8):
            offset=np.array([.25 if bit&(1<<i) else -.25 for i in (2,1,0)])
            pos=np.floor(center+p.mapping[:3,:3]@offset+.5).astype('i')
            require(((pos>=0)&(pos<p.target)).all(),'Outside the source projection')
            weights+=derivative[tuple(pos.T)]
        weights*=p.ratio/8
    field=np.zeros(foreground.shape,'f')
    field[index][a]=1
    volume=p.push(field)
    relative=abs(float(volume.sum(dtype='d'))/(len(coord)*p.ratio)-1.)
    field[index][a]=np.where(weights>=0,1.,-1.)
    update=p.push(field)
    return update,float(np.abs(weights).sum()),relative


def replay(selected,predictor,source,projector,foreground,x):
    """Recompute central differences in the original working and higher precisions."""
    m=predictor.models
    a,b=predictor.params['slope'],predictor.params['offset']
    states=[network.state_dict() for network in m]
    t=torch.tensor(x,requires_grad=True).unsqueeze(0)
    z,s=forward(t,states,a,b)
    require(z.item()==source['raw'] and s.item()==source['score'],'Different E forward result')
    grad=torch.autograd.grad(z[0],t)[0][0,0].detach().numpy()
    fp64=[{k:v.double() for k,v in state.items()} for state in states]
    for target in selected:
        i=target['index']
        f,actual,loss=active_direction(projector,foreground,i,grad)
        signal=target['projection']
        total=float((grad.astype('d')*f).sum())
        require(math.isclose(actual,target['d_logit'],abs_tol=1.e-12,rel_tol=1.e-5) and
                signal['target']==target['d_logit'] and signal['projection']==total and
                math.isclose(actual,signal['direct'],abs_tol=1.e-12,rel_tol=1.e-5) and
                loss==signal['volume_error'] and loss<=1.e-5,'Projected signal changed')
        for key,network,dtype in [('double',fp64,'d'),('working',states,'f')]:
            baseline=x.astype(dtype)
            values=[]
            for step in (0.,1./32.,-1./32.):
                modified=baseline.copy()
                modified[0]+=f.astype(dtype)*step
                with torch.no_grad():
                    y=forward(torch.from_numpy(modified)[None],network,a,b)
                values.append([q.item() for q in y])
            for j,(tag,ref) in enumerate([('raw','raw'),('p','score')]):
                c,u,v=[r[j] for r in values]
                expected=total/32. if not j else total/32.*source['score']*(1-source['score'])*a
                actual=dict(baseline=c-source[ref],positive=u-c,negative=v-c,half=(u-v)/2,
                            peak=max(abs(u-c),abs(v-c)),tied=c==u==v,linear=expected,
                            error=abs((u-v)/2-expected))
                require(actual==target['differences'][key][tag],'Finite response failed to reproduce')


def statistics(rec):
    if not rec:
        return None
    def order(v):
        vals=sorted(v)
        k=len(vals)//2
        return dict(minimum=vals[0],median=(vals[k]+vals[(len(vals)-1)//2])/2,maximum=vals[-1])
    ref=dict(total=len(rec),end=sum(x['end'] for x in rec),
             volume_error=max(x['projection']['volume_error'] for x in rec),precision={})
    for k in ('area','relative','d_score','d_logit'):
        ref[k]=order(x[k] for x in rec)
    for key in ('working','double'):
        ref['precision'][key]={}
        for outcome in ['raw','p']:
            rows=[x['differences'][key][outcome] for x in rec]
            ref['precision'][key][outcome]=dict(tied=sum(v['tied'] for v in rows),
                drift=max(abs(v['baseline']) for v in rows),
                **{k:order(v[k] for v in rows) for k in ('half','peak','linear','error')})
    return ref


def check(root):
    where=root/study.FOLDER
    file=where/'summary.json'
    start=digest(file)
    summary=read(file)
    meta,rows,observations,raw,models=study.setup(root)
    require(meta==summary['method']==read(where/'method.json'),'Stale response check')
    counts={k:{n:0 for n in ['zero','weak','active']} for k in ['raw','score']}
    comparisons=[[],[]]
    population=changed=all_planes=distinct=missing=tests=0
    checks=dict(grid=0.,signed=0.,magnitude=0.)
    links={}
    for i,(row,obs,expected) in enumerate(zip(rows,observations,raw,strict=True)):
        path=where/f'{i:03}.json'
        require(not path.is_symlink(),'Changed response file')
        links[path.name]=digest(path)
        receipt=read(path)
        result=receipt['result']
        require(receipt['key']==dict(i=i,input=study.ex.canonical(obs),method=study.ex.canonical(meta))
                and receipt['checksum']==study.ex.canonical(result) and
                (result is not None)==row['accepted'],'Source record changed')
        if result is None:
            continue
        classifier=models[row['origin']['center']]
        frozen=classifier.pack(expected[str(obs['header']['mask'])]['E'])
        require((result['raw'],result['score'],result['slope'])==
                (frozen['raw'],frozen['p'],classifier.params['slope']), 'Changed group-specific score')
        found=matches(result,obs['result'])
        profile=result['profile']
        population+=1
        tests+=found
        all_planes+=profile['tissue']
        for key,c in counts.items():
            for label in c:
                c[label]+=profile[key][label]
        for k in checks:
            checks[k]=max(checks[k],profile['checks'][k]['maximum'])
        if not found:
            continue
        changed+=1
        missing+=profile['missing']
        distinct+=profile['comparators']
        field=root/study.capture.FOLDER/'fields'
        labels,_,proj,_=study.capture.load(field,row,obs['header']['labels'])
        mask=labels>0
        require(np.array_equal(mask.sum((1,2)),result['planes']['pixels']),'Changed source areas')
        x=study.train.tensor(root,row)
        replay(result['fields'].values(),classifier,result,proj,mask,x)
        for pair in result['comparison']:
            for j,k in enumerate(pair):
                if k is not None:
                    comparisons[j].append(result['fields'][str(k)])
    expected=dict(records=len(rows),accepted=population,missing=len(rows)-population,tissue=all_planes,
                  affected=changed,absent=missing,distinct=distinct,**counts,checks=checks,
                  target=statistics(comparisons[0]),matched=statistics(comparisons[1]))
    require(expected==summary['summary'] and study.ex.canonical(links)==summary['receipts']
            and set(links)=={f.name for f in where.glob('[0-9]*.json')}
            and start==digest(file) and study.version(root)==meta,'Incorrect aggregation')
    study.ex.pin(where/'recheck.json',dict(source=start,verifier=digest(Path(__file__)),
                 comparisons=len(comparisons[0]),selected_planes=tests,
                 functional_evaluations=tests*6,checked_profiles=population,verified_planes=all_planes))
    print('Verified',all_planes,'tissue plane counts,',tests,'distinct selected planes and',
          tests*6,'ensemble evaluations.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    check(parser.parse_args().root)
