"""Exploratory L1S follow-up. The original activity rule stays fixed."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import torch

from cortex import geometry, sensitivity, networks
from cortex.study import (center_capture as capture, center_experiments as ex,
                          center_lock as frozen, center_planes as original,
                          center_trace_check as trace, center_train as train,
                          plane_response as response)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

FOLDER='weak-planes'
PLAN=ex.PLAN.parent/'weak-planes.md'
KIND='E'


def version(root):
    source=root/original.FOLDER
    proof=read(source/'recheck.json')
    require(proof['source']==digest(source/'summary.json') and
            proof['checker']==digest(Path(trace.__file__)), 'Missing original derivative audit')
    return dict(study='WHV-L1S',plan=digest(PLAN),source=digest(Path(__file__)),
                method=original.signature(root),previous=digest(source/'recheck.json'),
                floor=response.FLOOR,step=response.STEP,kind=KIND,
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (response,original,trace,capture,ex,frozen,train,sensitivity,geometry,networks)})


def setup(root):
    torch.set_num_threads(2)
    meta=version(root)
    doc,rows,stored,rules,raw=trace.read_source(root,original)
    anatomy=capture.verify(root,rows)
    checked=trace.check(doc,rows,stored,rules,anatomy)
    folder=root/original.FOLDER
    receipt=read(folder/'recheck.json')
    require(all(receipt[k]==v for k,v in checked.items()) and receipt['records_digest']==ex.canonical(
            {f'{i:03}.json':digest(folder/f'{i:03}.json') for i in range(len(rows))}),
            'Calculation or plane receipts changed')
    where=root/train.FOLDER
    files=read(where/'complete.json')
    groups={row['origin']['center'] for row in rows}
    models={g:ex.models(where,files,rules,ex.mask_for(g),[KIND])[KIND] for g in groups}
    require(all(m.net is not None for m in models.values()),'Missing E calibration')
    return meta,rows,stored,raw,models


def single_change(net,x,projector,mask,g,pixels,ad,ag,reference,i):
    direction,checks=response.perturbation(projector,mask,i,g,ag[i])
    changes=response.symmetric(net,x,direction,g,reference)
    occupied=np.flatnonzero(pixels)
    return dict(index=i,area=int(pixels[i]),relative=float(pixels[i]/pixels.max()),
                end=bool(i in (occupied[0],occupied[-1])),
                d_score=float(ad[i]),d_logit=float(ag[i]),projection=checks,
                differences=changes)


def analyze(net,x,p,mask,baseline,old):
    d,g,factor,check=response.gradients(net,x,baseline)
    data,pairs,pixels,ad,ag=response.profiles(p,mask,d,g,factor,old)
    data['checks']['grid']=check
    signal={}
    for i in sorted({j for pair in pairs for j in pair if j is not None}):
        signal[str(i)]=single_change(net,x,p,mask,g,pixels,ad,ag,baseline,i)
    return dict(profile=data,comparison=[list(pair) for pair in pairs],fields=signal,
                slope=net.slope,raw=baseline['raw'],score=baseline['p'],factor=factor,
                planes=dict(pixels=pixels.tolist(),logit=ag.tolist(),probability=ad.tolist()))


def case(root,row,previous,raw,predictor):
    if not row['accepted']:
        return None
    where=root/capture.FOLDER/'fields'
    label,_,proj,_=capture.load(where,row,previous['header']['labels'])
    expected=raw[str(previous['header']['mask'])][KIND]
    data=train.tensor(root,row)
    baseline=predictor.score(data,expected)
    old=previous['result']['results'][KIND][0]
    return analyze(predictor.net,data,proj,label>0,baseline,old)


def describe(fields):
    if not fields:
        return None
    def measures(vals):
        return dict(minimum=min(vals),median=float(median(vals)),maximum=max(vals))
    out=dict(total=len(fields),end=sum(int(v['end']) for v in fields))
    for key in ('area','relative','d_score','d_logit'):
        out[key]=measures([v[key] for v in fields])
    out['volume_error']=max(v['projection']['volume_error'] for v in fields)
    out['precision']={}
    for precision in ['working','double']:
        out['precision'][precision]={}
        for k in ['raw','p']:
            terms=[v['differences'][precision][k] for v in fields]
            out['precision'][precision][k]=dict(
                tied=sum(int(r['tied']) for r in terms),drift=max(abs(r['baseline']) for r in terms),
                **{name:measures([r[name] for r in terms]) for name in ('half','peak','linear','error')})
    return out


def summarize(values):
    items=[r for r in values if r is not None]
    require(items,'No source profiles')
    profiles=[e['profile'] for e in items]
    result=dict(records=len(values),accepted=len(items),missing=len(values)-len(items),
                tissue=sum(p['tissue'] for p in profiles),
                affected=sum(bool(r['comparison']) for r in items),
                absent=sum(p['missing'] for p in profiles),
                distinct=sum(p['comparators'] for p in profiles))
    for name in ['score','raw']:
        result[name]={k:sum(r[name][k] for r in profiles) for k in ('zero','weak','active')}
        require(sum(result[name].values())==result['tissue'],'Unaccounted foreground plane')
    result['checks']={k:max(r['checks'][k]['maximum'] for r in profiles)
                      for k in ('grid','signed','magnitude')}
    for endpoint,name in enumerate(('target','matched')):
        fields=[item['fields'][str(pair[endpoint])] for item in items
                for pair in item['comparison'] if pair[endpoint] is not None]
        result[name]=describe(fields)
    n=result['score']['zero']+result['score']['weak']
    require(n==(result['target'] or {}).get('total',0) and
            n-result['absent']==(result['matched'] or {}).get('total',0),
            'Wrong selected counts')
    return result


def main(root):
    out=root/FOLDER
    require(not out.is_symlink(),'Unexpected results link')
    private(out)
    method,records,inputs,scores,heads=setup(root)
    ex.pin(out/'method.json',method)
    values=[]
    sources={}
    identity=ex.canonical(method)
    for i,(row,source,expected) in enumerate(zip(records,inputs,scores,strict=True)):
        path=out/f'{i:03}.json'
        require(i==row['i'] and not path.is_symlink(),'Invalid record location')
        key=dict(i=i,input=ex.canonical(source),method=identity)
        if not path.exists():
            output=case(root,row,source,expected,heads[row['origin']['center']])
            ex.pin(path,dict(key=key,result=output,checksum=ex.canonical(output)))
        item=read(path)
        entry=item['result']
        require(item==dict(key=key,result=entry,checksum=ex.canonical(entry)) and
                (entry is not None)==row['accepted'],'Changed response record')
        sources[path.name]=digest(path)
        values.append(entry)
        if (i+1)%20==0:
            print('L1S · derivative checks',i+1,'of',len(records),flush=True)
    summary=summarize(values)
    old=read(root/original.FOLDER/'summary.json')['overall']['models'][KIND]['stack']
    require(method==version(root) and summary['tissue']==old['tissue_planes']
            and summary['score']['active']==old['active_planes'] and
            set(sources)=={p.name for p in out.glob('[0-9]*.json')},'Original study changed')
    ex.pin(out/'summary.json',dict(method=method,receipts=ex.canonical(sources),summary=summary))
    print('Rechecked',summary['tissue'],'source tissue planes using the fixed E networks.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    main(cli.parse_args().root)
