"""WHV-L1S. Derivatives of the center-excluded AD score on the three original axes."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
from pathlib import Path
import time

import numpy as np
import torch

from cortex import geometry,sensitivity
from cortex.study import (brainlat_prepare as prep,center_train as train,center_lock as lock,
                          center_capture as capture,center_experiments as experiments,
                          center_networks as nets,source_planes as original)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


FOLDER='center-planes'
KINDS=nets.ARMS
NAMES=('SI','AP','RL')
FLOOR=sensitivity.FLOOR


def signature(root):
    return dict(omitted=experiments.signature(root),capture=capture.method(root),
                labels=digest(root/capture.FOLDER/'index.json'),floor=FLOOR,
                analysis=digest(Path(__file__)),software={m.__name__:digest(Path(m.__file__))
                for m in (sensitivity,geometry,experiments,original)})


def intervals(p,g,tissue):
    """As in S1, undo integration and orientation before taking absolute values."""
    v=g
    for j in (2,1,0):
        v=geometry.reduce_axis(v,p.matrices[j].T.tocsr(),j)
    v=np.transpose(v,p.orientation[:,0].astype(int))
    v=np.flip(v,axis=tuple(np.flatnonzero(p.orientation[:,1]<0)))
    require(v.shape==tissue.shape and np.isfinite(v).all(),'Invalid source coordinates')
    signed=np.sum(v,where=tissue,dtype='d')
    a=np.where(tissue,np.abs(v),0.)
    return float(signed),[a.sum(axis=tuple(i for i in range(3) if i!=j),dtype='d') for j in range(3)]


def subcells(p,gradients,tissue):
    """Share the eight quadrature coordinates across models. Keep a bounded buffer."""
    delta=[p.mapping[:3,:3]@f for f in itertools.product((-.25,.25),repeat=3)]
    signed={k:0. for k in gradients}
    absolute={k:[np.zeros(n) for n in tissue.shape] for k in gradients}
    for base in range(0,len(tissue),8):
        points=np.column_stack(np.nonzero(tissue[base:base+8]))
        points[:,0]+=base
        for start in range(0,len(points),65536):
            loc=points[start:start+65536]
            mid=geometry.apply(p.mapping,loc)
            values={k:np.zeros(len(loc)) for k in gradients}
            for shift in delta:
                idx=np.floor(mid+shift+.5).astype('i')
                require(((idx>=0)&(idx<p.target)).all(),'Unsupported tissue subcell')
                target=tuple(idx.T)
                for k,g in gradients.items():
                    values[k]+=g[target]
            for k,v in values.items():
                v*=p.ratio/8
                signed[k]+=float(v.sum())
                magnitude=np.abs(v)
                for j,bins in enumerate(absolute[k]):
                    bins+=np.bincount(loc[:,j],weights=magnitude,minlength=len(bins))
    return {k:(signed[k],absolute[k]) for k in gradients}


def plane_summary(signed,magnitudes,pixels,forward):
    """Apply the original S1 activity and 90% definitions independently on each axis."""
    require(pixels.shape==magnitudes.shape and np.isfinite(magnitudes).all() and
            (magnitudes>=0).all() and (magnitudes[pixels==0]==0).all(),'Invalid source profile')
    total=float(magnitudes.sum())
    err=abs(float(forward.sum()-signed))
    bound=max(float(np.abs(forward).sum()),total,FLOOR)
    require(np.isfinite([total,err,bound]).all() and err<=5e-6*bound,
            'Failed native derivative identity')
    active=int((magnitudes>FLOOR).sum())
    count=None
    if total>FLOOR and active:
        mass=np.cumsum(np.sort(magnitudes/total)[::-1])
        count=1+int(np.searchsorted(mass,.90))
        require(1<=count<=int((pixels>0).sum()),'Bad concentration count')
    return dict(active=active,total=total,error=err,scaled_error=err/bound,frames_for_90=count)


def dimensions(p,tissue):
    orient=p.orientation[:,0].astype(int).tolist()
    require(sorted(orient)==[0,1,2] and tissue.shape==p.shape and tissue.any(),'Invalid anatomy')
    pixels=[tissue.sum(axis=tuple(k for k in range(3) if j!=k)) for j in range(3)]
    axes=[dict(physical=NAMES[o],acquired=len(a),brain=int((a>0).sum()))
          for o,a in zip(orient,pixels,strict=True)]
    return axes,pixels


def profiles(p,gradients,tissue,reduced):
    tissue=np.asarray(tissue,dtype=bool)
    axes,pixels=dimensions(p,tissue)
    require(reduced.shape==p.target and np.isfinite(reduced).all() and
            all(v.shape==p.target and np.isfinite(v).all() for v in gradients.values()),
            'Inconsistent inputs to source calculation')
    p.support(tissue)
    if not gradients:
        return axes,{}
    values=({k:intervals(p,v,tissue) for k,v in gradients.items()} if p.axis else
            subcells(p,gradients,tissue))
    results={}
    for k,v in gradients.items():
        signed,absolute=values[k]
        forward=v.astype('d')*reduced
        row=[plane_summary(signed,a,n,forward) for a,n in zip(absolute,pixels,strict=True)]
        require(np.allclose([z['total'] for z in row],row[0]['total'],atol=FLOOR,rtol=1.e-11),
                'Derivative mass differs by axis')
        results[k]=row
    return axes,results


def compare(p,gradients,tissue,reduced,measurements):
    """Recompute the released stack with the original single-axis implementation."""
    for kind,g in gradients.items():
        reference=sensitivity.profile(p,g,tissue,reduced)
        z=measurements[kind][0]
        require(reference['active']==z['active'] and reference['frames_for_90']==z['frames_for_90']
                and np.isclose(reference['total'],z['total'],rtol=1.e-11,atol=FLOOR),
                'First-axis calculation differs from S1')


def analyze(p,tissue,x,models,expected,replay):
    gradients={}
    calls={}
    for k in KINDS:
        model=models[k]
        score=model.score(x,expected[k])
        calls[k]=score['call'] is not None
        if model.net is not None:
            gradients[k]=sensitivity.intensity_gradient(model.net,x if k in ('E','V') else x[:1],
                                                        score['p'])
    axes,results=profiles(p,gradients,tissue,x[1])
    if replay:
        compare(p,gradients,tissue,x[1],results)
    return dict(accepted=True,axes=axes,interval=bool(p.axis),decisions=calls,results=results)


def one(root,out,row,models,raw,stamp,replay):
    header,failed=experiments.subject(row,raw)
    header.update(replay=replay,labels=stamp)
    i=row['i']
    target=out/f'{i:03}.json'
    require(not target.is_symlink(),'Unexpected record link')
    expected=raw[i][str(header['mask'])]
    require(row['accepted']==all(k in expected for k in KINDS),'Incomplete prediction record')
    if not target.exists():
        if failed is None:
            labels,_,proj,_=capture.load(root/capture.FOLDER/'fields',row,stamp)
            data=analyze(proj,labels>0,train.tensor(root,row),models,expected,replay)
        else:
            data=failed
        experiments.pin(target,dict(header=header,result=data,check=experiments.canonical(data)))
    record=read(target)
    data=record['result']
    require(record==dict(header=header,result=data,check=experiments.canonical(data))
            and row['accepted']==data['accepted'],'Invalid source derivative receipt')
    if failed is None:
        require([r['brain'] for r in data['axes']]==row['brain_axes'] and
                [r['acquired'] for r in data['axes']]==row['shape'] and
                data['interval']==(row['coverage']['integration']=='interval') and
                sorted(r['physical'] for r in data['axes'])==sorted(NAMES),
                'Original geometry has changed')
        for k in KINDS:
            model=models[k]
            require((k in data['results'])==(model.net is not None) and
                    data['decisions'][k]==(model.pack(expected[k])['call'] is not None),
                    'Changed calibration or operating point')
    else:
        require(data==failed and stamp is None and not replay,'Lost technical exclusion')
    return data


def group(data):
    good=[r for r in data if r['accepted']]
    report=dict(planned=len(data),accepted=len(good),excluded=len(data)-len(good),
                aligned=sum(r['interval'] for r in good),
                stack_axis=dict(Counter(r['axes'][0]['physical'] for r in good)),models={})
    for k in KINDS:
        scores=sum(k in r['results'] for r in good)
        info=dict(scores=scores,uncalibrated=len(good)-scores,decisions=sum(
            r['decisions'][k] for r in good))
        for axis in ('stack',*NAMES):
            entries=[]
            for r in good:
                j=0 if axis=='stack' else [z['physical'] for z in r['axes']].index(axis)
                ok=k in r['results']
                value=r['results'][k][j] if ok else {}
                entries.append(dict(ok=ok,**r['axes'][j],**value))
            a=original.aggregate(entries)
            a['maximum_relative_error']=max((x['scaled_error'] for x in entries if x['ok']),
                                              default=None)
            require(0<=a['active_planes']<=a['evaluable_planes']<=a['tissue_planes']<=a['planes']
                    and a['failed']==len(good)-scores,'Inconsistent source plane accounting')
            info[axis]=a
        report['models'][k]=info
    return report


def run(root):
    start=time.monotonic()
    torch.set_num_threads(2)
    out=root/FOLDER
    private(out)
    require(not out.is_symlink(),'Unexpected review location')
    method=signature(root)
    experiments.pin(out/'method.json',method)
    where=root/train.FOLDER
    obj,proof,rows,raw=lock.verify(root,where)
    stamps=capture.verify(root,rows)
    heads={c:experiments.models(where,proof,obj['calibrations'],experiments.mask_for(c),KINDS)
           for c in prep.GROUPS}
    items={c:[] for c in prep.GROUPS}
    seen=Counter()
    checked=0
    for i,(r,stamp) in enumerate(zip(rows,stamps,strict=True)):
        require(r['i']==i,'Misplaced case')
        c=r['origin']['center']
        again=False
        if r['accepted']:
            key=(c,r['coverage']['integration'])
            seen[key]+=1
            again=seen[key]==1 or seen[key]%10==0
            checked+=int(again)
        items[c].append(one(root,out,r,heads[c],raw,stamp,again))
        if (i+1)%10==0:
            print('L1S · original planes',i+1,'of',len(rows),flush=True)
    groups={c:group(v) for c,v in items.items()}
    total=group([r for subset in items.values() for r in subset])
    require(method==signature(root) and total['planned']==prep.SIZE and
            total['accepted']==sum(seen.values()),'Source changed during replay')
    experiments.pin(out/'summary.json',dict(method=method,observations=experiments.canonical(items),
                                            replay=checked,groups=groups,overall=total))
    print('L1S derivatives verified for',total['accepted'],'supported inputs in',
          round(time.monotonic()-start,1),'s',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
