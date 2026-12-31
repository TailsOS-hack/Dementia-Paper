"""WHV-E2. Run as a script with the verified Cortex 1.8 Python interpreter.

No network, no DICOM on disk and no new clinical predictions. Array reindexing
uses the original pilot anatomy only after the canonical pixels match exactly.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import plistlib
import sys

HERE=Path(__file__).resolve().parent
CHECKOUT=HERE.parents[1]
RESOURCES=Path(sys.executable).resolve().parents[2]
PLAN=CHECKOUT/'docs/whole-volume/orientation-challenge.md'

if __name__=='__main__':
    if not sys.flags.isolated or not sys.dont_write_bytecode or RESOURCES.name!='Resources':
        raise RuntimeError('Use the packaged runtime with -I -B')
    sys.path.insert(0,str(RESOURCES))
    sys.path.append(str(HERE))
    import frame_fixture as fx
else:
    from cortex.study import frame_fixture as fx

import numpy as np
import torch

from cortex import (anatomy,cutoff,dicom_io,geometry,inference,intervention,map_comparison,networks,
                    readout,scan,scene,sensitivity)
from cortex.study import prepare

require=fx.check
LIMIT=1.e-6
OUTPUT='frame-audit-18'
MODULES=(anatomy,cutoff,dicom_io,geometry,inference,intervention,map_comparison,networks,readout,scan,scene,
         sensitivity,prepare)


def digest(file):
    require(file.is_file() and not file.is_symlink(),'Regular private file required')
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size<20_000_000,
            'Missing or invalid analysis record')
    return json.loads(path.read_bytes())


def save(file,record):
    require(not file.is_symlink() and not file.parent.is_symlink(),'Unexpected record link')
    if file.exists():
        require(read(file)==record,'An earlier result disagrees')
    else:
        with file.open('x') as f:
            json.dump(record,f,allow_nan=False,sort_keys=True,indent=2)
            f.write('\n')


def components(where):
    root=where/'cortex'
    manifest=where/'CORTEX-SHA256.txt'
    require(not root.is_symlink() and not manifest.is_symlink(),'Unexpected release link')
    entries={}
    for line in manifest.read_text().splitlines():
        d,rel=line.split('  ',1)
        p=root/rel
        require(not Path(rel).is_absolute() and p.resolve()==p and p.is_relative_to(root)
                and '..' not in Path(rel).parts and rel not in entries and digest(p)==d,
                'Bad release digest or resource name')
        entries[rel]=d
    files={q.relative_to(root).as_posix() for q in root.rglob('*') if q.is_file()}
    require(files==set(entries) and len(files)==35 and
            {'weights/release.json','weights/candidate.pt','atlas/synthseg-2.0.onnx',
             'fine/synthseg2pc_only.onnx','intervention.py','series_menu.py'}<=files,'Unexpected release files')
    return entries


def runtime():
    require(sys.flags.isolated and sys.dont_write_bytecode and
            sys.version_info[:2]==(3,12) and
            Path(sys.prefix).resolve()==RESOURCES/'runtime' and
            Path(fx.__file__).resolve()==HERE/'frame_fixture.py','Unexpected Python runtime')
    package=RESOURCES/'cortex'
    for module in MODULES:
        require(Path(module.__file__).resolve().is_relative_to(package),'Changed inference library')
    for module in (np,torch):
        require(Path(module.__file__).resolve().is_relative_to(RESOURCES/'runtime'),
                'Unexpected numerical library')
    info=RESOURCES.parent/'Info.plist'
    spec=plistlib.loads(info.read_bytes())
    require((spec['CFBundleShortVersionString'],spec['CFBundleVersion'])==('1.8','12'),
            'Use the Cortex 1.8 build under review')
    data=components(RESOURCES)
    for rel,d in data.items():
        if rel.endswith('.py'):
            require(d==digest(CHECKOUT/'cortex'/rel),'Source checkout and app disagree')
    require(anatomy.MODEL_DIGEST==data['atlas/synthseg-2.0.onnx'],'Changed atlas')
    return dict(resources=digest(RESOURCES/'CORTEX-SHA256.txt'),count=len(data),info=digest(info),
                plan=digest(PLAN),challenge=digest(Path(__file__)),fixture=digest(Path(fx.__file__)),
                torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads())


def model():
    folder=RESOURCES/'cortex/weights'
    card=read(folder/'release.json')
    engine=inference.Ensemble.load(folder/'candidate.pt',card['sha256'])
    require(card['version']=='WHV-P1' and engine.arm==card['arm']=='E' and
            tuple(networks.SEEDS)==(101,307,809) and len(engine.models)==3 and
            all(sum(p.numel() for p in m.parameters())==25213 for m in engine.models)
            and cutoff.fingerprint(card['cutoff'])==card['cutoff_sha256'],'Incorrect app candidate')
    cutoff.check_card(card['cutoff'],engine)
    return engine


def study(root,net):
    run=root/'run'
    lock=read(run/'lock.json')
    sha=digest(run/'lock.json')
    prior=read(root/'report/validation.json')
    approval=(root/'selection.sha256').read_text().strip()
    require(sha==prior['lock']==approval==(run/'lock.sha256').read_text().strip()
            and lock['candidate']==prior['candidate']==net.arm=='E'
            and lock['version']=='WHV-P1' and lock['n']==32 and
            lock['inference']==digest(Path(inference.__file__)) and
            lock['method']==digest(run/'method.json'),'Unrecognized selection')
    item=lock['arms']['E']
    cal=item['calibration']
    release=read(RESOURCES/'cortex/weights/release.json')
    require(digest(run/'frozen/E.pt')==item['sha256']==net.fingerprint and
            (net.slope,net.offset,net.threshold)==(cal['slope'],cal['offset'],cal['threshold'])
            and {k:release[k] for k in ('cutoff','cutoff_sha256')}==read(root/'cutoff-band/descriptor.json'),
            'Incorrect frozen parameters')
    data=root/'tensors/index.json'
    table=read(data)
    method=read(run/'method.json')
    require(method['data']==digest(data) and
            method['architecture']==digest(Path(networks.__file__)) and
            method['preprocessing']==table['geometry']==digest(Path(geometry.__file__))
            and method['epochs']==36 and method['seeds']==list(networks.SEEDS)
            and tuple(table['channels'])==geometry.CHANNELS,'Different study inputs')
    rows=table['participants']
    require(Counter((r['split'],r['y']) for r in rows)==
            Counter({('train',0):11,('train',1):21,('val',0):4,('val',1):7})
            and len({r['pixel'] for r in rows})==43 and all(
            r['coverage']['covered']==r['coverage']['brain']>0 and
            r['atlas']==anatomy.MODEL_DIGEST for r in rows),'Unauthorized roster or anatomy')
    stamp=dict(app=runtime(),lock=sha,data=digest(data),prior=digest(root/'report/validation.json'),
               model=net.fingerprint,version='WHV-E2')
    return stamp,rows,prior['models']['E']


def tensor(root,i,row):
    f=root/'tensors'/f'case_{i:03}.npz'
    require(digest(f)==row['tensor'],'Model tensor changed')
    with np.load(f,allow_pickle=False) as a:
        require(str(a['source'])==row['cache'] and str(a['version'])==digest(Path(geometry.__file__)),
                'Wrong input or projection')
        x=a['x']
    require(x.shape==(10,64,64,64) and np.isfinite(x).all() and x.dtype==np.float32,
            'Invalid classifier tensor')
    return x


def volume(root,i,row):
    require(row['split']=='train','Engineering re-encoding restricted to training images')
    f=root/'development'/f'case_{i:03}.npz'
    require(digest(f)==row['cache'],'Different source cache')
    with np.load(f,allow_pickle=False) as a:
        require(str(a['source'])==row['sha256'] and str(a['atlas'])==anatomy.MODEL_DIGEST,
                'Different pilot array')
        v,labels=a['volume'],a['labels']
    require(v.shape==labels.shape==tuple(row['shape']) and v.dtype==np.float32 and
            labels.dtype==np.uint8 and set(np.unique(labels))<=set(anatomy.LABELS)
            and hashlib.sha256(v.tobytes()).hexdigest()==row['pixel'],'Wrong pixels')
    return v,labels


def exact(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def calibrated(net,expl):
    z=math.fsum(expl.raw)/3
    predicted=1./(1.+math.exp(-net.slope*z-net.offset))
    verdict=predicted>=net.threshold
    error=abs(predicted-expl.probability)
    require(error<=LIMIT and verdict==expl.called_ad and net.threshold==expl.threshold
            and tuple(expl.layer)==(16,16,16),'Mismatch of member outputs or target')
    return error


def replay(root,rows,prior,net):
    ids=[k for k,v in enumerate(rows) if v['split']=='val']
    require(len(ids)==11 and all(len(prior[k])==11 for k in ('probabilities','logits','explanation')),
            'Wrong historical comparison size')
    maximum=0.
    for j,i in enumerate(ids):
        x=tensor(root,i,rows[i])
        p,z=net.predict(x)
        expl=net.explain(x)
        maximum=max(maximum,calibrated(net,expl))
        require(prior['probabilities'][j]==float(p[0])==expl.probability and
                prior['logits'][j]==z[0].tolist()==expl.raw and
                (p[0]>=net.threshold)==expl.called_ad and
                prior['explanation'][j]['layer']==list(expl.layer),'App replay differs')
        source=root/'report/attribution'/f'E_{j:02}.npz'
        require(source.is_file() and not source.is_symlink(),'Missing original attribution')
        with np.load(source,allow_pickle=False) as f:
            require(exact(f['signed'],expl.signed) and exact(f['components'],expl.components),
                    'Different signed field or component bytes')
    return dict(records=len(ids),exact=True,independent_score_error=maximum)


def check_cutoff(net,expl,info,card):
    x=math.fsum(expl.raw)/3
    near=abs(net.threshold-expl.probability)<=LIMIT or any(
        lo<=x<=hi for lo,hi in card['guards'])
    base=expl.called_ad
    possibilities=[n for n,t in [(1,card['endpoints'][2]),(2,card['endpoints'][0])]
                   if (x>=t)!=base]
    minimum=None if near else min(possibilities,default=0)
    require(info.get('cutoff')==dict(near=near,minimum=minimum),'Wrong cutoff omission summary')
    omit=[sum(expl.raw[j] for j in range(3) if j!=i)/2 for i in range(3)]
    scores=[1./(1.+math.exp(-net.slope*v-net.offset)) for v in omit]
    require(info['members']['changes']==sum((p>=net.threshold)!=base for p in scores)
            and abs(info['members']['low']-min(scores))<=LIMIT and
            abs(info['members']['high']-max(scores))<=LIMIT,'Wrong member omission summary')


def field_pair(info,layer,raw,other):
    fields={}
    if layer is not None:
        require(raw is not None and 'peak' in info,'Missing primary view')
        fields['original']=(info['peak'],layer,raw)
    else:
        require(raw is None and not other and 'peak' not in info,'Unexpected fallback view')
    if other:
        require('unavailable' not in other,'Alternative view calculation failed')
        for row,image,f in other['views']:
            key=row['key']
            require(key in ('foreground','tissue') and key not in fields,'Unrecognized field')
            fields[key]=(row['peak'],image,f)
    for peak,overlay,field in fields.values():
        require(np.isfinite(field).all() and field.max()>0 and overlay.shape==field.shape and
                overlay.dtype==np.uint8 and list(np.unravel_index(field.argmax(),field.shape))==peak,
                'Unexpected mask or peak location')
    return fields


def measure(net,case,structures,card):
    explanation=net.explain(case.features)
    others={}
    info,layer,raw=scene.scores(case,structures,net,comparison=others)
    require(info['threshold']==net.threshold and info['identity']==net.fingerprint[:12]
            and info['p']==explanation.probability and info['layer']==[16,16,16]
            and (info['target']=='AD')==explanation.called_ad,'Different explanation target')
    check_cutoff(net,explanation,info,card)
    return dict(expl=explanation,info=info,fields=field_pair(info,layer,raw,others),
                calibrated=calibrated(net,explanation))


def stored_image(v,labels,features,net,card):
    frame=np.eye(4)
    structures=scan.Anatomy(prepare.as_byte(v),frame,labels,labels,frame,{},'fixed reference')
    case=geometry.prepare(v,labels)
    require(np.array_equal(case.features,features),'Original tensor could not be reconstructed')
    result=measure(net,case,structures,card)
    derivative=sensitivity.intensity_gradient(net,features,result['expl'].probability)
    traces=fx.independent_profile(derivative,labels>0,case.projector.grid)
    result.update(traces=traces,grid=case.projector.grid,image=structures.display)
    return result


def profiles(info,counts,shares,step):
    n=int((counts>0).sum())
    profile=info.get('profile')
    if profile is None:
        require(not shares.any(),'Missing derivative trace')
        return 0.,0
    require(len(profile['pixels'])==len(profile['shares'])==len(counts)
            and np.array_equal(profile['pixels'],counts[::step]) and
            profile['brain']==n and profile['acquired']==len(counts)
            and not np.any(np.asarray(profile['shares'])[counts[::step]==0]),
            'Wrong intensity trace coordinates')
    error=float(np.max(abs(np.array(profile['shares'])-shares[::step])))
    require(error<=LIMIT,'Different per-plane sensitivity')
    return error,profile['active']


def comparisons(ref,now):
    a,b=ref['expl'],now['expl']
    delta=float(abs(a.probability-b.probability))
    logit=float(np.max(abs(np.asarray(a.raw)-b.raw)))
    signed=float(np.max(abs(a.signed-b.signed)))
    require(max(delta,logit,signed)<=LIMIT and a.called_ad==b.called_ad
            and a.threshold==b.threshold and a.signed.shape==b.signed.shape==(64,64,64)
            and ref['info']['members']['changes']==now['info']['members']['changes']
            and ref['info']['cutoff']==now['info']['cutoff'],'Score or explanation drift')
    require(set(ref['fields'])==set(now['fields']),'View availability changed')
    unrounded=0.
    for key,(position,layer,raw) in ref['fields'].items():
        peak,actual,other=now['fields'][key]
        require(peak==position and np.array_equal(layer,actual),'View or peak shifted')
        unrounded=max(unrounded,float(np.max(abs(other-raw))))
    return dict(score=delta,logit=logit,signed=signed,unrounded=unrounded,
                calibrated=max(ref['calibrated'],now['calibrated']))


def trial(v,labels,x,net,card,ref,assignment):
    k,r,kind=assignment
    basis=fx.rotations(k)[r]
    raw,m,meta=dicom_io.read_scan(fx.encode(v,basis,kind))
    fx.verify_pixels(v,basis,raw,m,meta)
    aligned,frame=geometry.display_grid(raw,m)
    require(np.array_equal(v,aligned),'Wrong canonical pixels')
    display=prepare.as_byte(aligned)
    require(exact(display,ref['image']),'Different atlas input')
    transform=np.linalg.solve(frame,m)
    fx.verify_corners(v,basis,raw,transform)
    native=geometry.reslice(labels,frame,m,raw.shape,0)
    require(np.array_equal(native,fx.reorder(labels,basis)) and
            np.array_equal(geometry.reslice(native,m,frame,v.shape,0),labels),
            'Anatomical labels changed')
    anatomy_record=scan.Anatomy(display,frame,labels,native,m,{},'verified anatomy replay')
    case=geometry.prepare(raw,native,m)
    counts,shares=ref['traces'][k]
    n=int((counts>0).sum())
    plane=case.coverage
    require(case.projector.axis and plane['acquired']==raw.shape[0] and
            plane['covered']==plane['brain']==n and plane['background']==len(raw)-n and
            np.allclose(np.linalg.solve(frame,case.projector.grid),ref['grid'],rtol=0.,atol=1.e-10),
            'Incorrect model coordinates or plane coverage')
    # Reference uses one cubic millimeter for each original voxel.
    rel=abs(case.features[1].sum(dtype='d')*np.linalg.det(ref['grid'][:3,:3])/counts.sum()-1.)
    discrepancy=float(np.max(abs(x-case.features)))
    require(rel<1.e-5 and discrepancy<=LIMIT,'Model representation changed')
    actual=measure(net,case,anatomy_record,card)
    errors=comparisons(ref,actual)
    profile,active=profiles(actual['info'],counts,shares,int(basis[k,0]))
    errors.update(profile=profile,tensor=discrepancy,mass=float(rel))
    return dict(assignment=list(assignment),acquired=len(raw),tissue=n,active=active,
                views=sorted(actual['fields']),errors=errors)


def generated(period=149):
    """A clean, asymmetrical, simulated 1 mm input. No scanner or participant rows."""
    z,y,x=np.ogrid[-65:67,-67:69,-69:71]
    radius=z*z+.96*y*y+.92*x*x
    label=np.zeros(radius.shape,'u1')
    for sign,pair in ((-1,[3,2,4,17,18]),(1,[42,41,43,53,54])):
        side=x<0 if sign==-1 else x>=0
        for bound,k in zip((59,47,18),pair[:3],strict=True):
            label[side&(radius<bound**2)]=k
        label[(x-sign*24)**2+(y-10)**2+.53*(z-1)**2<8**2]=pair[3]
        label[(x-sign*22)**2+(y+7)**2+.64*(z+3)**2<6**2]=pair[4]
    signal=np.where(np.isin(label,(2,41)),807,np.where(np.isin(label,(4,43)),172,486))
    # Use a prime period longer than the largest dimension. The old pattern
    # repeated several mirror-image sections exactly along each axis.
    volume=np.where(label>0,signal+((z+3*x+8*y)%period),0).astype('f')
    return volume,label


def exercise(net,card):
    v,labels=generated()
    x=geometry.prepare(v,labels).features
    ref=stored_image(v,labels,x,net,card)
    tests=[]
    for job in [(0,5,0),(1,6,1),(2,4,2),(2,7,3)]:
        tests.append(trial(v,labels,x,net,card,ref,job))
    print('Four synthetic packaged trials passed.',len(ref['fields']),'maps per trial.')
    print('Worst errors',{k:max(r['errors'][k] for r in tests) for k in tests[0]['errors']})


def summary(records):
    expected=fx.schedule()
    require(len(records)==32 and all(len(row)==3 for row in records),'Incomplete challenge')
    flat=[]
    for row,spec in zip(records,expected,strict=True):
        for item,target in zip(row,spec,strict=True):
            require(item['assignment']==list(target) and
                    0<item['tissue']<=item['acquired'] and 0<=item['active']<=item['tissue']
                    and len(set(item['views']))==len(item['views']) and
                    set(item['views'])<={'original','foreground','tissue'} and
                    (not item['views'] or 'original' in item['views']),'Invalid trial evidence')
            flat.append(item)
    fields=('score','logit','signed','unrounded','calibrated','profile','tensor','mass')
    def describe(values):
        return dict(records=len(values),**{k:sum(v[k] for v in values) for k in
                                        ('acquired','tissue','active')},
                    overlays={k:sum(k in v['views'] for v in values) for k in
                              ('original','foreground','tissue')})
    require(len(flat)==96 and all(set(v['errors'])==set(fields) and
            all(np.isfinite(q) and 0<=q and (k=='unrounded' or q<=(1.e-5 if k=='mass' else LIMIT))
                for k,q in v['errors'].items()) for v in flat),'Wrong trial count or measurement')
    groups={k:describe([v for v in flat if v['assignment'][2]==i]) for i,k in enumerate(fx.FORMATS)}
    axes={str(j):describe([v for v in flat if v['assignment'][0]==j]) for j in range(3)}
    return dict(overall=describe(flat),formats=groups,axes=axes,
                maximum={k:max(v['errors'][k] for v in flat) for k in fields})


def run(root):
    os.umask(0o077)
    require(root.resolve().is_dir() and not root.is_symlink() and
            not root.resolve().is_relative_to(CHECKOUT) and
            not root.resolve().is_relative_to(RESOURCES.parent.parent),'Private root required')
    destination=root/OUTPUT
    require(not destination.is_symlink(),'Unexpected audit link')
    destination.mkdir(exist_ok=True,mode=0o700)
    net=model()
    card=read(RESOURCES/'cortex/weights/release.json')['cutoff']
    stamp,rows,prior=study(root,net)
    save(destination/'method.json',stamp)
    held=replay(root,rows,prior,net)
    save(destination/'replay.json',held)
    print('Verified model, member scores, calls and field bytes on 11 reused tensors.',flush=True)
    indices=[i for i,row in enumerate(rows) if row['split']=='train']
    trials=fx.schedule()
    items=[]
    for j,(i,plan) in enumerate(zip(indices,trials,strict=True)):
        where=destination/f'{j:02}.json'
        if where.exists():
            q=read(where)
            require(q['method']==digest(destination/'method.json') and
                    q['input']==rows[i]['tensor'],'Unverified partial run')
            values=q['trials']
        else:
            v,labels=volume(root,i,rows[i])
            x=tensor(root,i,rows[i])
            ref=stored_image(v,labels,x,net,card)
            values=[trial(v,labels,x,net,card,ref,job) for job in plan]
            save(where,dict(method=digest(destination/'method.json'),input=rows[i]['tensor'],
                            trials=values))
            del x,v,labels,ref
        items.append(values)
        print('E2 · complete orientations',3*len(items),'of 96',flush=True)
    result=summary(items)
    require(study(root,net)==(stamp,rows,prior),'Study identity changed')
    save(destination/'summary.json',dict(method=stamp,replay=held,**result))
    print('Verified the complete orientation challenge.',result['overall'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--study',type=Path)
    group.add_argument('--synthetic',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    runtime()
    if args.synthetic:
        exercise(model(),read(RESOURCES/'cortex/weights/release.json')['cutoff'])
    else:
        run(args.study)
