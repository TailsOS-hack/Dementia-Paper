"""WHV-V2. Anatomical masks only on the fixed five-volume atlas release.

No diagnosis, metadata features, clinical labels or dementia weights are used.
All grids and comparisons remain local. These public atlases are unsuitable for
inferring diagnostic accuracy, and these outputs must not be redistributed.
"""
from __future__ import annotations
import argparse
from itertools import product
from pathlib import Path
import time
import numpy as np
import SimpleITK as sitk
from cortex import anatomy,geometry,scan
from cortex.study import atlas_overlap as boxes,atlas_sources as source
from cortex.study import prepare,atlas_axes
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


STEPS={'fine':1.,'coarse':1.5}
SCHEDULE=tuple(product(range(5),STEPS))
# Atlas folder index, left/right hand-labelled values and corresponding model IDs.
REGIONS={
 'hippocampus':(0,(101,102,104,105,106),(1,2,4,5,6),17,53),
 'amygdala':(1,(26,),(126,),18,54),
 'pallidum':(2,(2,),(5,),13,52),
 'thalamus':(2,(3,),(6,),10,49),
}
SUPPORT={0:{0,1,2,4,5,6,101,102,104,105,106},
         1:{0,26,126},
         2:set(range(7))}


def frame(img):
    """ITK 5 MINCImageIO preserves MINC RAS. Cortex uses S,A,R / z,y,x."""
    require(sitk.Version_ITKMajorVersion()==5,'This MINC reader is specific to ITK 5')
    require(img.GetDimension()==3 and img.GetNumberOfComponentsPerPixel()==1,
            'Expected scalar 3D atlas')
    linear=np.asarray(img.GetDirection()).reshape(3,3)*img.GetSpacing()
    transform=np.eye(4)
    transform[:3,:3]=linear
    transform[:3,3]=img.GetOrigin()
    matrix=transform[np.ix_([2,1,0,3],[2,1,0,3])]
    boxes.diagonal(matrix)
    # Verify physical coordinates using an independent library call at all corners.
    for q in product(*[(0,k-1) for k in img.GetSize()]):
        x,y,z=img.TransformIndexToPhysicalPoint(q)
        require(np.allclose(geometry.apply(matrix,q[::-1]),[z,y,x],rtol=0,atol=1e-7),
                'Incorrect direction, handedness or origin')
    return matrix


def minc(path):
    info=sitk.ImageFileReader()
    info.SetImageIO('MINCImageIO')
    info.SetFileName(str(path))
    info.ReadImageInformation()
    shape=info.GetSize()
    require(len(shape)==3 and max(shape)<=1024 and min(shape)>=160 and
            np.prod(shape)<=300_000_000 and
            np.allclose(info.GetSpacing(),.3,rtol=0,atol=1.e-6),'Unexpected native atlas spacing')
    img=info.Execute()
    matrix=frame(img)
    require(tuple(img.GetSize())==tuple(shape),'Atlas dimensions changed')
    return img,matrix


def extract_regions(labels,k):
    """Store the positive support, never a dense 4D one-hot reference."""
    require(labels.ndim==3 and labels.dtype.kind in 'iu' and k in SUPPORT,
            'Invalid reference array')
    require(0<np.count_nonzero(labels)<=8_000_000,'Unexpected reference extent')
    xyz=np.column_stack(np.nonzero(labels))
    value=labels[tuple(xyz.T)]
    require(set(np.unique(value))|{0}==SUPPORT[k],'Source label key mismatch')
    data={}
    for name,(folder,left,right,_,_) in REGIONS.items():
        if folder!=k:
            continue
        pair=[xyz[np.isin(value,ids)] for ids in (left,right)]
        require(all(len(item)>0 for item in pair),'Missing manual reference')
        data[name]=pair
    return data


def downsample(raw,matrix,step):
    require(raw.dtype==np.float32 and np.isfinite(raw).all() and step in STEPS.values(),
            'Invalid T1 reference')
    v,dst=geometry.display_grid(raw,matrix,step=step)
    limits=geometry.apply(matrix,geometry.bounds(raw.shape))
    extent=geometry.apply(dst,geometry.bounds(v.shape))
    require(np.allclose(extent.min(0),limits.min(0),rtol=0,atol=1.e-6) and
            (limits.max(0)<=extent.max(0)+2.e-6).all() and
            (limits.max(0)>extent.max(0)-step-2.e-6).all() and
            np.isfinite(v).all() and min(v.shape)>=64,'Resampling lost field of view')
    return v,dst


def inputs(path,step):
    img,matrix=minc(path)
    x=sitk.GetArrayViewFromImage(img)
    raw=np.asarray(x,dtype='f')
    return downsample(raw,matrix,step)


def proof(src):
    return dict(version='WHV-V2',release=source.RELEASE,files=digest(src/'atlas-files.json'),
                labels=source.PROOF,atlas=anatomy.MODEL_DIGEST,
                analysis=digest(Path(__file__)),steps=STEPS,
                methods={m.__name__:digest(Path(m.__file__)) for m in
                         (boxes,source,prepare,geometry,scan,anatomy,atlas_axes)},
                protocol=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/anatomical-agreement.md'))


def index(root):
    src=root/'atlas5'
    out=root/'anatomical-agreement'
    private(out)
    source.check(src)
    signature=proof(src)
    stamp=out/'proof.json'
    if not stamp.exists():
        write_json(stamp,signature)
    require(read(stamp)==signature,'Changed method or source')
    return src,out,digest(stamp)


def key(i,step):
    require(type(i) is int and (i,step) in SCHEDULE,'Invalid scheduled analysis')
    return f'{i:02}-{step}'


def read_result(out,i,res,method):
    name=key(i,res)
    data=read(source.file(out,name+'.json'))
    require((data['method'],data['i'],data['resolution'])==(method,i,res),
            'Changed estimation or source order')
    if data['accepted']:
        path=source.file(out,name+'.npz')
        require(digest(path)==data['archive'],'Changed structure labels')
        with np.load(path,allow_pickle=False) as f:
            pred,grid=f['labels'],f['frame']
        require(pred.dtype==np.uint8 and pred.ndim==3 and
                list(pred.shape)==data['shape'] and
                np.allclose(boxes.diagonal(grid)[1],1.,rtol=0,atol=1.e-7) and
                set(np.unique(pred))<=set(anatomy.LABELS),'Invalid label map')
        return data,pred,grid
    require('failure' in data and 'archive' not in data,'Missing processing failure')
    return data,None,None


def verify_axes(root):
    """Validate all stored values and physical frames independently of ITK."""
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(2)
    src,out,method=index(root)
    files=[*source.FILES,*(source.reference(d,i)
                         for d in source.DIRECTORIES for i in range(5))]
    results=[]
    for n,name in enumerate(files,1):
        path=source.file(src,name)
        img,matrix=minc(path)
        results.append(atlas_axes.audit(path,sitk.GetArrayViewFromImage(img),matrix,n<=5))
        del img
        print(f'MINC verification · {n}/20',flush=True)
    require(proof(src)==read(out/'proof.json') and source.check(src)==read(src/'atlas-files.json'),
            'Changed inputs or analysis during verification')
    atlas_axes.crosscheck(results)
    receipt=dict(method=method,files=results)
    path=out/'coordinates.json'
    if path.exists():
        require(read(path)==receipt,'Changed MINC verification')
    else:
        write_json(path,receipt)


def checked(out,method):
    stamp=source.file(out,'coordinates.json')
    data=read(stamp)
    require(data['method']==method and len(data['files'])==20 and
            all(entry['verified'] for entry in data['files']),'Incomplete MINC verification')
    atlas_axes.crosscheck(data['files'])
    return digest(stamp)


def inference(root):
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(2)
    src,out,method=index(root)
    check_id=checked(out,method)
    for n,(i,res) in enumerate(SCHEDULE,1):
        name=key(i,res)
        info=out/(name+'.json')
        if info.exists():
            read_result(out,i,res,method)
            continue
        start=time.monotonic()
        vol,matrix=inputs(source.file(src,source.FILES[i]),STEPS[res])
        item=dict(i=i,resolution=res,method=method)
        try:
            segmentation=scan.isolate(vol,matrix)
        except ValueError as exc:
            item.update(accepted=False,failure=str(exc)[:154])
        else:
            # Characterize routine QC separately. Never drop a mask from
            # comparison based on image contrast or completeness.
            try:
                geometry.qc(vol,segmentation.original_labels,matrix)
                item.update(qc=True)
            except ValueError as exc:
                item.update(qc=False,note=str(exc)[:154])
            target=out/(name+'.npz')
            with target.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,labels=segmentation.labels,frame=segmentation.display_frame)
            target.with_suffix('.tmp').replace(target)
            item.update(accepted=True,shape=list(segmentation.labels.shape),archive=digest(target))
            del segmentation
        del vol
        write_json(info,item)
        read_result(out,i,res,method)
        print(f'Atlas · {n}/{len(SCHEDULE)} · {time.monotonic()-start:.1f} s',flush=True)
    require(proof(src)==read(out/'proof.json'),'Method changed during processing')
    bundle=dict(method=method,axes=check_id,files=[digest(out/(key(*k)+'.json')) for k in SCHEDULE])
    if (out/'completed.json').exists():
        require(read(out/'completed.json')==bundle,'A mask record changed')
    else:
        write_json(out/'completed.json',bundle)
    print('All technical inputs accounted for. No classification performed.',flush=True)


def comparison(inputs,truth):
    result={step:{} for step,(_,p,_) in inputs.items() if p is not None}
    for folder in range(len(source.DIRECTORIES)):
        matrix,references=truth(folder)
        for name,pair in references.items():
            _,_,_,a,b=REGIONS[name]
            for res,(_,pred,display) in inputs.items():
                if pred is None:
                    continue
                left,right=pair
                x=boxes.side(left,matrix,pred,display,a,b)
                y=boxes.side(right,matrix,pred,display,b,a)
                result[res][name]=dict(left=boxes.statistics([x]),right=boxes.statistics([y]),
                       both=boxes.statistics([x,y]),
                       integration_error=max(x['integration_error'],y['integration_error']))
        del references
    require(all(set(group)==set(REGIONS) for group in result.values()),
            'Incomplete structure linkage')
    return result


def mean(data):
    valid=np.array([x for x in data if x is not None],float)
    require(np.isfinite(valid).all(),'Nonfinite estimate')
    return dict(n=len(valid),missing=len(data)-len(valid),mean=float(valid.mean()) if len(valid) else None)


def estimates(data):
    require(len(data)==5 and all(set(person)<=set(STEPS) for person in data),
            'Incorrect technical denominator')
    out={}
    error=[]
    for res in STEPS:
        rows=[person[res] for person in data if res in person]
        region={}
        for name in REGIONS:
            side={}
            for k in ('left','right','both'):
                items=[row[name][k] for row in rows]
                if items:
                    require(all(set(i)==set(items[0]) for i in items),'Missing endpoint')
                    side[k]={v:mean([i[v] for i in items]) for v in items[0]}
                    side[k]['empty']=sum(i['predicted_mm3']==0 for i in items)
            error.extend(row[name]['integration_error'] for row in rows)
            region[name]=side
        out[res]=dict(n=len(rows),failed=5-len(rows),regions=region)
    both=[person for person in data if set(person)==set(STEPS)]
    delta={name:mean([p['coarse'][name]['both']['dice']-p['fine'][name]['both']['dice']
                      for p in both]) for name in REGIONS}
    return dict(n=5,results=out,matched=len(both),coarse_minus_fine=delta,
                largest_integral_error=max(error) if error else None)


def load_reference(src,i,k):
    path=source.file(src,source.reference(source.DIRECTORIES[k],i))
    image,matrix=minc(path)
    return matrix,extract_regions(sitk.GetArrayViewFromImage(image),k)


def report(root):
    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(2)
    src,out,method=index(root)
    completed=read(source.file(out,'completed.json'))
    require(completed==dict(method=method,axes=checked(out,method),
                            files=[digest(out/(key(*k)+'.json')) for k in SCHEDULE]),
            'Unsealed anatomical inputs')
    items=[]
    outcomes={res:dict(qc=0,flags=0,failed=0) for res in STEPS}
    for i in range(5):
        inputs={res:read_result(out,i,res,method) for res in STEPS}
        for res,(info,_,_) in inputs.items():
            k='failed' if not info['accepted'] else ('qc' if info['qc'] else 'flags')
            outcomes[res][k]+=1
        items.append(comparison(inputs,lambda k:load_reference(src,i,k)))
        del inputs
        print(f'References · {i+1}/5',flush=True)
    summary=estimates(items)
    require(all(v['failed']==summary['results'][k]['failed'] and sum(v.values())==5
                for k,v in outcomes.items()),'Unaccounted input')
    summary['processing']=outcomes
    require(proof(src)==read(out/'proof.json') and source.check(src)==read(src/'atlas-files.json'),
            'Source or analysis changed during comparison')
    for name,value in [('comparisons',items),('summary',summary)]:
        package=dict(version='WHV-V2',method=method,completed=digest(out/'completed.json'),
                     **{name:value})
        path=out/(name+'.json')
        if path.exists():
            require(package==read(path),'Prior comparison changed')
        else:
            write_json(path,package)
    print('Completed the anatomical agreement checks. No individual results released.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('check','inference','report'))
    cli.add_argument('root',type=Path)
    args=cli.parse_args()
    {'check':verify_axes,'inference':inference,'report':report}[args.mode](args.root)
