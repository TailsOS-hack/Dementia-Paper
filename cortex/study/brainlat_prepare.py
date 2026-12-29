"""WHV-L1. Prepare all selected images at original precision without scoring."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy import ndimage

from cortex import anatomy, geometry, scan
from cortex.study import brainlat_audit as audit, brainlat_release as release, fit, prepare, harmony_prepare
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


GROUPS=('Besga',*release.SELECTED)
COUNTS={'Besga':{0:11,1:21},**audit.PLANNED}
SIZE=sum(sum(t.values()) for t in COUNTS.values())
VERSION='WHV-L1'
INPUT='center-development'


def signature(root):
    return dict(study=VERSION,release=digest(root/'bl-development/audit.json'),
                pilot=digest(root/'tensors/index.json'),atlas=anatomy.MODEL_DIGEST,
                method=digest(Path(__file__)),libraries={m.__name__:digest(Path(m.__file__))
                for m in (anatomy,geometry,scan,audit,release,fit,prepare,harmony_prepare)})


def integrity(values,expected,desc):
    require(np.allclose(values,expected,atol=2e-7,rtol=1e-5),desc)


def support(labels,projector):
    """Verify the enclosing box and the complete occupied projection on every axis."""
    occupied=labels>0
    c=projector.support(occupied)
    require(projector.ratio>0 and np.isfinite(projector.ratio) and c['margin']>=-1e-5,
            'Singular reduction or crop')
    boxes=ndimage.find_objects(occupied,max_label=1)[0]
    steps=geometry.apply(projector.mapping,
                         geometry.bounds(tuple(s.stop-s.start for s in boxes))+
                         np.array([s.start for s in boxes]))
    require(np.all(steps>=-.50001) and
            np.all(steps<=np.asarray(projector.target)-.49999),'Unsupported brain boundaries')
    counts=[]
    for k in range(3):
        cross=occupied.sum(axis=tuple(j for j in range(3) if j!=k),dtype='i8')
        present=np.flatnonzero(cross)
        require(len(present)>0 and present[0]==boxes[k].start and present[-1]+1==boxes[k].stop
                and np.all(cross[present]*projector.ratio>0),'Missing tissue projection')
        if projector.axis:
            # orientation maps input axes to canonical physical ones, possibly reversed.
            axis=int(projector.orientation[k,0])
            weights=np.asarray(projector.matrices[axis].sum(axis=0)).ravel()
            if projector.orientation[k,1]<0:
                weights=weights[::-1]
            require(len(weights)==len(cross) and np.all(weights[present]>0),
                    'Lost a tissue plane at an integration boundary')
        counts.append(int(len(present)))
    require(c['covered']==c['brain']==counts[0] and c['acquired']==labels.shape[0],
            'Incorrect plane count')
    return c,counts


def describe(x,labels,matrix,grid,coverage,metrics):
    require(x.shape==(10,64,64,64) and np.isfinite(x).all() and x.dtype==np.float32 and
            labels.dtype==np.uint8 and labels.ndim==3,'Malformed prepared input')
    projection=geometry.Projector(labels.shape,matrix,grid)
    check,planes=support(labels,projection)
    require(check==coverage,'Changed coverage')
    counts=np.bincount(labels.ravel(),minlength=61)
    require(set(np.flatnonzero(counts))<=set(anatomy.LABELS),'Unrecognized segmentation label')
    total=int(counts[1:].sum())
    fractions=np.array([sum(counts[k] for k in group)/total for group in geometry.REGIONS])
    sums=x[1:].sum((1,2,3),dtype='d')
    integrity(sums[0],total*projection.ratio,'Lost tissue mass')
    integrity(sums[1:]/sums[0],fractions,'Inconsistent tissue channels')
    require(np.isfinite(list(metrics.values())).all() and metrics['white']>metrics['gray']>metrics['fluid']
            and np.all(x[1:]>=0) and np.all(x[2:].sum(axis=0)<=x[1]+1e-5)
            and (not projection.axis or np.max(x[1])<=1.0001) and np.ptp(x[0])>0,
            'Invalid tissue or signal values')
    spacing=geometry.verify(matrix)
    ml=total*abs(np.linalg.det(matrix[:3,:3]))/1000
    require(abs(ml-metrics['ml'])<.1,'Inconsistent physical volume')
    return dict(coverage=coverage,brain_axes=planes,shape=list(map(int,labels.shape)),
                spacing=spacing.tolist(),metrics=metrics,ratios=fractions.tolist(),
                segmentation=hashlib.sha256(np.ascontiguousarray(labels)).hexdigest(),
                grid=grid.tolist(),mass_error=float(abs(sums[0]/(total*projection.ratio)-1.)))


def origins(root):
    selected=audit.validate(root,read(root/'bl-development/audit.json'))
    rows=[]
    for i,v in enumerate(fit.manifest(root/'tensors')):
        if v['split']!='train':
            continue
        rows.append(dict(center='Besga',index=i,digest=v['tensor'],age=float(v['age']),y=v['y'],
                         vendor='',field='',sex=None,original_code=v['code'],issues=[]))
    for row,screen in selected:
        rows.append({**{k:row[k] for k in ('center','index','age','y','vendor','field','sex')},
                     'digest':screen['digest'],'issues':screen['issues'],
                     'coded_frames':int(screen.get('q',0)>0)+int(screen.get('s',0)>0)})
    require(len(rows)==SIZE==281 and Counter((r['center'],r['y']) for r in rows)==
            {(c,y):n for c,cl in COUNTS.items() for y,n in cl.items()},'Unexpected composition')
    return rows


def original(root,item):
    i=item['index']
    info=fit.manifest(root/'tensors')[i]
    file=root/'development'/f'case_{i:03}.npz'
    require(info['split']=='train' and item['digest']==info['tensor'] and
            not file.is_symlink() and digest(file)==info['cache'],'Ineligible pilot case')
    with np.load(file,allow_pickle=False) as z:
        require(str(z['atlas'])==anatomy.MODEL_DIGEST and str(z['source'])==info['sha256'],
                'Mismatched historical source')
        labels=z['labels']
    with fit.load_array(root/'tensors',i,info) as z:
        x=z['x']
        record=describe(x,labels,np.eye(4),z['grid'],info['coverage'],info['metrics'])
        integrity(z['ratios'],record['ratios'],'Original tissue fractions changed')
    return x,dict(accepted=True,**record)


def new(root,item):
    if item['issues']:
        return None,dict(accepted=False,stage='intake',failure=item['issues'][0])
    f=root/'bl-development'/'images'/f"{item['index']:04}.nii"
    require(not f.is_symlink() and digest(f)==item['digest'],'Unverified intake image')
    image=audit.verify_header(f)
    a=audit.frame(image)
    require(a['axes'] and a['mm'] and a['spacing'],'Incorrect preparation assignment')
    raw,affine=harmony_prepare.volume(f)
    try:
        structures,case=scan.analyze(raw,affine)
    except ValueError as err:
        return None,dict(accepted=False,stage='anatomy',failure=str(err)[:180])
    require(raw.shape==structures.original_labels.shape and
            case.coverage['acquired']==image.shape[2],'Lost a source frame')
    record=describe(case.features,structures.original_labels,affine,case.projector.grid,
                    case.coverage,case.metrics)
    return case.features,dict(accepted=True,**record)


def process(root,row,i,target):
    begin=time.monotonic()
    if row['center']=='Besga':
        x,record=original(root,row)
    else:
        x,record=new(root,row)
    if x is not None:
        require(record['accepted'],'Missing acceptance')
        tmp=target.with_suffix('.pending')
        require(not target.is_symlink() and not tmp.is_symlink(),'Unexpected link')
        with tmp.open('wb') as f:
            np.save(f,x,allow_pickle=False)
        tmp.replace(target)
        record['tensor']=digest(target)
    return dict(i=i,origin=row,seconds=time.monotonic()-begin,**record)


def check(out,i,origin,result,verify=True):
    target=out/f'{i:03}.npy'
    require(result['origin']==origin and result['i']==i and not target.is_symlink(),
            'Different development record')
    if result['accepted']:
        c=result['coverage']
        require(not origin['issues'] and c['brain']==c['covered']==result['brain_axes'][0]>0
                and c['acquired']==result['shape'][0] and result['mass_error']<=1e-5 and
                release.ident(result['tensor']) and target.is_file(),'Bad image or atlas coverage')
        if verify:
            require(digest(target)==result['tensor'],'Tensor changed')
    else:
        require(origin['center']!='Besga' and not target.exists() and 'tensor' not in result
                and result['failure'] and result['stage']==('intake' if origin['issues'] else 'anatomy'),
                'Incomplete failure accounting')


def validate(root,verify=True):
    out=root/INPUT
    data=read(out/'index.json')
    require(data['method']==signature(root)==read(out/'method.json') and len(data['records'])==SIZE,
            'Invalid preparation receipt')
    for i,(origin,row) in enumerate(zip(origins(root),data['records'],strict=True)):
        path=out/f'{i:03}.json'
        require(not path.is_symlink() and read(path)==row,'Changed preprocessing result')
        check(out,i,origin,row,verify)
    return data['records']


def prepare_all(root):
    out=root/INPUT
    private(out)
    require(not out.is_symlink(),'Unexpected destination')
    method=signature(root)
    stamp=out/'method.json'
    if not stamp.exists():
        write_json(stamp,method)
    require(read(stamp)==method,'New preprocessing requires a separate directory')
    records=[]
    for i,row in enumerate(origins(root)):
        log=out/f'{i:03}.json'
        require(not log.is_symlink(),'Unexpected record link')
        if not log.exists():
            result=process(root,row,i,out/f'{i:03}.npy')
            check(out,i,row,result)
            write_json(log,result)
            print(f"L1 · volume {i+1}/{SIZE} · {result['seconds']:.1f} s",flush=True)
        rec=read(log)
        check(out,i,row,rec)
        records.append(rec)
    data=dict(method=method,records=records)
    index=out/'index.json'
    if not index.exists():
        write_json(index,data)
    require(read(index)==data,'Development roster changed')
    validate(root)
    print('L1 full coverage verified, usable',sum(r['accepted'] for r in records))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    prepare_all(cli.parse_args().root)
