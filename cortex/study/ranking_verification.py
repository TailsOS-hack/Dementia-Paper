"""WHV-P3/P4. Recompute complete and matched concordance from verified training records.

Run only after both original reports are complete. Preserve all original files.
Reordered pairs are recovered from the two saved indices and training labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
import warnings
from pathlib import Path
import numpy as np
import torch

from cortex import networks
from cortex.study import (fit,freeze,numeric_audit,matched_ranking,paired_ranking,
                          ranking_recheck as check,center_capture as store)
from cortex.study.prepare import digest,require
from cortex.study.overlap import read
from cortex.study.cache import private


FOLDER='ranking-recheck'
CONTRASTS=(('E','regional'),('E','regional_only'),('B','A'),('E','A'),('E','B'))


def signatures(root):
    p=root/'paired-ranking'
    q=root/'matched-ranking'
    pp,qq=[read(d/'summary.json') for d in (p,q)]
    for d,doc,size in [(p,pp,1386),(q,qq,144)]:
        require(doc['method']==digest(d/'method.json') and doc['proof']==digest(d/'proof.json')
                and len(read(d/'proof.json'))==size,'Invalid ranking receipt')
    require(qq['p3']==digest(p/'summary.json') and read(q/'method.json')==matched_ranking.method(root)
            and read(p/'method.json')==paired_ranking.signature(root,'mps'),
            'An earlier report changed')
    return dict(p3=qq['p3'],p4=digest(q/'summary.json'),code=digest(Path(__file__)),
                audit=digest(Path(check.__file__)),explicit=digest(Path(numeric_audit.__file__)),
                numpy=np.__version__,torch=str(torch.__version__))


def explicit(x,y,pos,neg):
    """Original optimizer with explicit sums instead of matrix-vector dispatch."""
    use=np.ones(len(x),bool)
    use[[pos,neg]]=False
    width=x.shape[1]
    mean=x[use].mean(0)
    spread=x[use].std(0)
    spread[spread<1.e-8]=1.
    scaled=(x-mean)/spread
    penalty=np.r_[np.full(width,max(2.,width/2)),.01]
    b=numeric_audit.fit(scaled[use],y[use],penalty)
    return np.einsum('ij,j->i',scaled[[pos,neg]],b[:-1],optimize=False)+b[-1]


def compare_control(x,y,pos,neg):
    # Count the original platform warnings locally. Require finite agreement
    # and equality of every rank under both independent arithmetic checks.
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter('always',RuntimeWarning)
        original=paired_ranking.controls(x,y,(int(pos),int(neg)))
    observed=Counter()
    for item in log:
        msg=str(item.message)
        require(item.category is RuntimeWarning and msg in {
                'divide by zero encountered in matmul','overflow encountered in matmul',
                'invalid value encountered in matmul','underflow encountered in matmul'},
                'Unexpected control diagnostic')
        observed[msg]+=1
    a=explicit(x,y,pos,neg)
    b=check.margins(x,y,pos,neg)
    combined=np.stack([original,a,b])
    votes=check.orders(combined[:,0],combined[:,1])
    require(np.ptp(votes)==0.,'A control rank changed across arithmetic or optimizers')
    diff=np.abs(combined[1:]-original)
    relative=diff/np.maximum(1.,np.abs(original))
    require(np.max(relative[0])<1.e-5 and np.max(relative[1])<1.e-4,
            'Control scores differ materially across arithmetic or optimizers')
    return float(votes[0]),diff.max(1),relative.max(1),observed


def controls(features,y,p,c):
    absolute=np.zeros(2)
    relative=np.zeros(2)
    counts=Counter()
    matrices={}
    affected=0
    for k in freeze.CONTROLS:
        matrix=np.empty((len(p),len(c)))
        for i,pos in enumerate(p):
            for j,neg in enumerate(c):
                v,err,scale,messages=compare_control(features[k],y,pos,neg)
                matrix[i,j]=v
                absolute=np.maximum(absolute,err)
                relative=np.maximum(relative,scale)
                counts.update(messages)
                affected+=int(bool(messages))
        matrices[k]=matrix
    return matrices,dict(absolute=absolute.tolist(),relative=relative.tolist(),
                         warnings=dict(counts),affected=affected)


def inputs(root):
    """Use original integrated values with a second computation for each control array."""
    data=fit.Partition(root/'tensors','E','train')
    rows=fit.manifest(root/'tensors')
    require(len(data.ids)==32 and all(rows[i]['split']=='train' for i in data.ids),
            'Only the 32 historical training records belong here')
    features={k:[] for k in freeze.CONTROLS}
    def reduce(a):
        # Sum in double precision in a different order. Check against the locked
        # 64-feature implementation, then use its float32 reductions exactly.
        require(a.shape==(64,64,64),'Malformed coarse-grid input')
        b=a.reshape(4,16,4,16,4,16)
        independent=b.astype('d').sum(axis=(5,3,1)).ravel()/(16**3)
        exact=b.mean(axis=(1,3,5)).ravel()
        require(np.allclose(independent,exact,atol=1.e-5,rtol=0.),'Block average changed')
        return exact
    for slot,i in enumerate(data.ids):
        r=rows[i]
        with fit.load_array(root/'tensors',i,r) as arr:
            require(np.array_equal(data.x[slot].numpy(),arr['x']),'Incorrect tensor order')
            features['regional'].append(arr['ratios'])
            features['mask'].append(reduce(arr['x'][1]))
            features['background'].append(reduce(arr['bg']))
        features['age'].append([r['age']])
        features['age_code'].append([r['age'],int(r['code'])-1])
        features['acquisition'].append([*r['shape'],*[r['metrics'][z] for z in ('white','gray','fluid')]])
    return data,{k:np.array(v,'d') for k,v in features.items()}


@torch.inference_mode()
def spatial(weights,held,x,expected):
    model=networks.make_model('E').cpu().eval()
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    batch=x[held]
    raw,q=model(batch,capture=True)
    require(np.array_equal(raw.numpy(),expected),'Full 3D vote changed')
    # A second readout uses explicit double-precision sums and includes the fc intercept.
    a=q.double().mean((2,3,4))
    spatial=((a[:,:networks.WIDTH]*model.fc.weight.double()).sum(1)+model.fc.bias.double())
    atlas=(a[:,networks.WIDTH:]-model.centre.double())/model.spread.double()
    regional=(atlas*model.regional.weight.double()).sum(1)
    error=float((spatial+regional-raw.double()).abs().max())
    require(np.isfinite(error) and error<.001,'3D component decomposition changed')
    return dict(regional_only=regional.numpy(),spatial_only=spatial.numpy()),error


def read_models(folder,kinds,data,matrix):
    proof=read(folder/'proof.json')
    size=(*matrix.shape,3,2)
    v={k:np.full(size,np.nan) for k in kinds}
    arms=set(kinds)&{'A','B','E'}
    keys={}
    worst=0.
    for name,(record_hash,weights_hash) in sorted(proof.items()):
        prefix,arm,seed=name.split('_')
        j=(101,307,809).index(int(seed))
        require(prefix.isdigit() and len(prefix)==3 and arm in arms,'Incorrect sample key')
        f=folder/(name+'.json')
        w=folder/(name+'.pt')
        require(digest(f)==record_hash and digest(w)==weights_hash,'Changed checkpoint')
        doc=read(f)
        held=doc['excluded_ids']
        y=[int(data.y[s]) for s in held]
        require(sorted(y)==[0,1] and doc['arm']==arm and doc['seed']==int(seed) and
                doc['training_ids']==[i for i in range(32) if i not in held] and
                doc['model_hash']==weights_hash,'Incorrect training set or checkpoint')
        order=[y.index(1),y.index(0)]
        pair=tuple(held[s] for s in order)
        require(keys.setdefault(prefix,pair)==pair,'Inconsistent held-out pair')
        coords=np.argwhere(matrix==32*pair[0]+pair[1])
        require(len(coords)==1,'Unexpected or duplicated pair')
        a,b=coords[0]
        require(not np.isfinite(v[arm][a,b,j]).any(),'Duplicate seed')
        z=np.asarray(doc['excluded_logits'],'d')
        v[arm][a,b,j]=z[order]
        if arm=='E':
            parts,error=spatial(w,held,data.x,z)
            for part,values in parts.items():
                v[part][a,b,j]=values[order]
            worst=max(worst,error)
    keep=matrix>=0
    for k in kinds:
        require(np.isfinite(v[k][keep]).all() and np.isnan(v[k][~keep]).all(),
                'Wrong evaluated sample')
    require(len(keys)==int(keep.sum())==len(set(keys.values())),'Incomplete matched records')
    return v,keys,worst


def merge(data):
    """Aggregate each three-model score first, retaining all seed comparisons."""
    combined=data.sum(axis=2)/3
    return check.orders(combined[:,:,0],combined[:,:,1]),check.orders(data[:,:,:,0],data[:,:,:,1])


def complete(votes,seeds,expected):
    shape=votes['A'].shape
    require((expected['pairs'],expected['people'],expected['draws'])==(231,32,10000) and
            shape==(21,11) and set(expected['models'])==set(votes),'Incomplete comparison')
    v={**votes,'B-A':votes['B']-votes['A']}
    names=list(v)
    matrix=np.stack(list(v.values()),axis=-1)
    result=check.crossed(np.zeros(shape,int),matrix,10000,57032)
    for j,name in enumerate(names):
        z=v[name]
        saved=expected['models'][name] if name!='B-A' else expected['contrast']
        require(result['estimate'][j]==saved['estimate'] and saved['interval']==
                [result['low'][j],result['high'][j]] and
                saved['omitted_range']==check.omission(z),'P3 estimate or reference changed')
        if name=='B-A':
            for i,k in enumerate(('A_better','equal','B_better')):
                require(saved[k]==int((np.sign(z)==i-1).sum()),'Incorrect win count')
            sv=seeds['B']-seeds['A']
            require(sv.mean(axis=(0,1)).tolist()==saved['per_seed'],'Wrong paired seed votes')
        else:
            for i,k in enumerate(('discordant','ties','concordant')):
                require(saved[k]==int((z==i*.5).sum()),'Incorrect rank tally')
            if name in seeds:
                seed=seeds[name]
                require(saved['disagree']==int((seed.max(2)!=seed.min(2)).sum()) and
                        saved['per_seed']==seed.mean((0,1)).tolist(),'Wrong seed summaries')
    return len(names)


def matched(votes,dist,expected):
    q=dict(votes)
    for a,b in CONTRASTS:
        q[a+'-'+b]=q[a]-q[b]
    require(sorted(q)==expected['columns'] and set(expected['groups'])=={'0','2','5'},
            'Wrong P4 set of comparisons')
    z=np.stack([q[k] for k in sorted(q)],axis=-1)
    checked={}
    for d in (0,2,5):
        selected=expected['groups'][str(d)]
        g=np.where(dist<=d,dist,-1)
        edges=g>=0
        require((selected['ad'],selected['cn'],selected['pairs'])==
                (np.any(edges,1).sum(),np.any(edges,0).sum(),edges.sum()),
                'Different matching problem')
        stats=check.crossed(g,z,10000,57044)
        full,best=check.enumerate_largest(g,z)
        require(stats==selected['all_pairs'] and full==selected['all_largest']
                and best==selected['closest'],'P4 enumeration or resampling differs')
        checked[str(d)]=dict(largest=full['assignments'],closest=best['assignments'],
                             undefined=stats['undefined'],measures=len(q))
    return checked


def score_matrix(values,mask):
    full=np.full(mask.shape,np.nan)
    selected=values[mask]
    full[mask]=check.orders(selected[:,:,0].sum(1),selected[:,:,1].sum(1))
    return full


def audit(root):
    method=signatures(root)
    data,x=inputs(root)
    y=data.y.numpy().astype(int)
    p,c=[np.where(y==label)[0] for label in (1,0)]
    ids=32*p[:,None]+c
    age=x['age_code'][:,0]
    groups=x['age_code'][:,1]
    d=np.abs(age[p,None]-age[None,c])
    gap=np.where((groups[p,None]==groups[None,c])&(d<=5),d,-1).astype(int)
    allowed=gap>=0
    p3,keys,_=read_models(root/'paired-ranking',('A','B'),data,ids)
    votes={};seeds={}
    for k in p3:
        votes[k],seeds[k]=merge(p3[k])
    comparisons,details=controls(x,y,p,c)
    votes.update(comparisons)
    previous=read(root/'paired-ranking'/'summary.json')['summary']
    verified=complete(votes,seeds,previous)
    print('P3 · all counts, seed comparisons, intervals and omissions verified',flush=True)
    p4,matched_keys,worst=read_models(root/'matched-ranking',
                  ('E','regional_only','spatial_only'),data,np.where(allowed,ids,-1))
    require(all(keys[k]==v for k,v in matched_keys.items()),'Different case-control assignment')
    for k,v in p4.items():
        votes[k]=score_matrix(v,allowed)
    selected=read(root/'matched-ranking'/'summary.json')['summary']
    report=matched(votes,gap,selected)
    require(method==signatures(root),'Changed analysis inputs')
    folder=root/FOLDER
    private(folder)
    store.store(folder/'summary.json',dict(method=method,controls=231*len(x),complete=verified,
                component_error=worst,matched=report,arithmetic=details))
    print('P4 · all estimates verified including direct enumeration of all largest matchings.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    args=cli.parse_args()
    torch.set_num_threads(4)
    audit(args.root)
