"""Build a versioned scene in memory. No DICOM headers or filenames are serialized."""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from skimage.measure import marching_cubes
import fast_simplification

from cortex.dicom_io import read_scan
from cortex.series_scope import WARNINGS, ORIGINAL_ONLY
from cortex.geometry import check, display_grid, prepare, reslice
from cortex.study.prepare import as_byte
from cortex.scan import isolate

ROOT = Path(__file__).resolve().parent
TEMPLATE = '9e8f3e010718989baa51cc2dc601858c1dbf56007659f896d82044753fe0da3f'


def public_geometry(raw,matrix):
    return (raw.shape==(189,233,197) and hashlib.sha256(raw.tobytes()).hexdigest()==TEMPLATE
            and np.allclose(matrix,np.diag([1.,-1.,-1.,1.]),atol=1e-5))


def mesh(mask,offset):
    # Extract a closed surface. Restrict processing to the label's local box.
    padded=np.pad(mask.astype(np.float32),2)
    level=ndi.gaussian_filter(padded,.52)
    iso=min(.49,float(level.max())*.68)
    v,f,_,_=marching_cubes(level,iso,allow_degenerate=False)
    v=np.ascontiguousarray(v+np.array(offset,dtype='f')-2)
    f=np.ascontiguousarray(f,dtype=np.int32)
    if len(f)>1800:
        goal=max(1500,min(48500,int(len(f)*.41)))
        v,f=fast_simplification.simplify(v,f,target_count=goal)
    # A few alternating Laplacian passes soften the voxel stair steps.
    n=len(v)
    i,j=f[:,[0,1,2]].ravel(),f[:,[1,2,0]].ravel()
    adj=coo_matrix((np.ones(len(i),dtype='f'),(i,j)),shape=(n,n)).tocsr()
    adj=adj+adj.T
    degree=np.maximum(1,np.asarray(adj.sum(axis=1)))
    for amount in [.54,-.40,.53,-.37,.48,-.31]:
        v+=amount*((adj@v)/degree-v)
    # Outward winding for x=R, y=S, z=P in Three.js.
    v=v[:,[2,0,1]].copy()
    v[:,2]*=-1
    a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]]
    if (np.cross(b-a,c-a)*a).sum()<0:f=f[:,[2,1,0]]
    return v,f


def regions(labels, names, heat, chunks, extra=False, step=1.):
    records=[]
    brain=(labels!=0)&(labels!=24)
    occ=ndi.gaussian_filter(brain.astype('f'),1.6/step)
    mass=np.bincount(labels.ravel(),weights=heat.ravel(),minlength=256)
    total=float(mass.sum())
    for k,box in enumerate(ndi.find_objects(labels),1):
        if box is None or k not in names or extra!=(k>=101):
            continue
        local=labels[box]==k
        offset=np.array([s.start for s in box])
        lm=ndi.center_of_mass(local)
        pts=np.argwhere(local)
        center=pts[np.argmin(np.square(pts-lm).sum(1))]+offset
        row=dict(id=k,name=names[k],center=center.tolist(),ml=round(len(pts)*step**3/1000,2),
                 contribution=float(mass[k]/total) if total>0 else None,n=0,nf=0)
        if len(pts)>=15:
            try:
                v,f=mesh(local,offset)
                vox=np.stack([v[:,1], -v[:,2], v[:,0]])
                ao=ndi.map_coordinates(occ,vox,order=1,mode='nearest')
                packed=np.empty((len(v),4),dtype='<i2')
                packed[:,:3]=np.rint(v*64)
                packed[:,3]=np.uint8(np.clip(1.13-.86*ao,.30,1.)*255)
                chunks.extend([packed.tobytes(),np.asarray(f,dtype='<u4').tobytes()])
                row.update(n=len(v),nf=len(f))
            except (ValueError,ArithmeticError,RuntimeError):
                pass
        records.append(row)
    return records


def package(meta,original,display,labels,heat,detail,names,extra_names,raw_heat=None,*,comparison=None):
    """All spatial fields share a canonical grid except the source frames."""
    check(display.shape==labels.shape==heat.shape==detail.shape,'Inconsistent scene geometry.')
    check(np.isfinite(heat).all(),'Invalid attribution.')
    arrays=[original,display,labels,heat,detail]
    check(all(a.dtype==np.uint8 for a in arrays),'Expected byte layers.')
    binary=[a.tobytes() for a in arrays]
    heat_raw=heat if raw_heat is None else raw_heat
    meta.update(format=2,original=list(original.shape),dims=list(display.shape))
    meta['regions']=regions(labels,names,heat_raw,binary,step=meta.get('step',1.)) if labels.any() else []
    meta['parcels']=regions(detail,extra_names,heat_raw,binary,extra=True) if extra_names else []
    if comparison and comparison.get('views'):
        # Append alternate volumes after the meshes so version 2 remains readable.
        check(meta.get('heat') and meta.get('mode') in ('template','scan') and
              1<=len(comparison['views'])<=2,'Invalid reference variants.')
        records=[]
        for info,layer,raw in comparison['views']:
            check(layer.shape==raw.shape==display.shape and layer.dtype==np.uint8 and
                  np.isfinite(raw).all() and raw.min()>=0 and
                  info['key'] in ('foreground','tissue') and
                  all(r['key']!=info['key'] for r in records),'Invalid alternative map.')
            shares=[]
            for volume,key in [(labels,'regions'),(detail,'parcels')]:
                if meta[key]:
                    mass=np.bincount(volume.ravel(),weights=raw.ravel(),minlength=256)
                    total=float(mass.sum())
                    check(total>0,'Missing comparison support.')
                    shares.extend(float(mass[r['id']]/total) for r in meta[key])
            binary.append(layer.tobytes())
            records.append(dict(**info,shares=shares))
        meta.update(format=3,comparison=dict(reversible=comparison['reversible'],
                                             wide=comparison['wide'],views=records))
    header=json.dumps(meta,allow_nan=False,separators=(',',':'),ensure_ascii=False).encode()
    return gzip.compress(struct.pack('<I',len(header))+header+b''.join(binary),compresslevel=4,mtime=0)


def display_mask(occupancy):
    # A boundary contact with zero overlap can leave approximately 1e-15 in
    # an interval reduction after an axis flip. Exclude sub-roundoff support
    # from the rendering percentile. Never modify inputs, gradients or coverage.
    return occupancy>np.finfo(np.float32).eps


def member_sensitivity(expl,ensemble):
    """Recompute the score with one seed omitted. Keep calibration fixed."""
    from scipy.special import expit
    values=np.asarray(expl.raw,'d')
    check(values.shape==(3,) and np.isfinite(values).all(),'Unexpected ensemble members.')
    entire=float(expit(values.mean()*ensemble.slope+ensemble.offset))
    check(abs(entire-expl.probability)<=1e-6,'Member scores do not reproduce prediction.')
    pairs=(values.sum()-values)/2
    reduced=expit(pairs*ensemble.slope+ensemble.offset)
    check(np.isfinite(reduced).all(),'Unstable score.')
    return dict(low=float(reduced.min()),high=float(reduced.max()),
                changes=int(np.count_nonzero((reduced>=ensemble.threshold)!=expl.called_ad)))


def map_test(net,x,explanation,comparison,projector,display_frame):
    """A secondary experiment must never suppress the verified primary output."""
    try:
        from cortex.intervention import study
        result=study(net,x,explanation,comparison,projector,display_frame)
        expected={'original'}
        if comparison:
            expected.update(meta['key'] for meta,_,_ in comparison.get('views',()))
        check(set(result)=={'version','frame','views'} and result['version']=='WHV-E3' and
              set(result['views'])==expected and np.shape(result['frame'])==(4,4) and
              len(json.dumps(result,allow_nan=False))<500_000,'Invalid map check.')
        keys={'sets','fractions','tissue','occupancy','amounts','factors','error','effects','residual'}
        for record in result['views'].values():
            if set(record)=={'unavailable'}:
                check(record['unavailable'] in ('support','amount','map'),'Unknown outcome.')
                continue
            check(set(record)==keys and set(record['effects'])=={'signal','anatomy','joint'}
                  and all(set(e)=={'drops','mean','extra','absolute'} for e in record['effects'].values()),
                  'Unknown intervention fields.')
        return result
    except (ArithmeticError,ValueError,RuntimeError,TypeError,AttributeError,
            IndexError,KeyError,ImportError,OSError,MemoryError):
        # Discard secondary result only. No traceback, patient string or input
        # data goes to the client. The earlier prediction and layers stand.
        return {'unavailable':True}


def scores(case,structures,ensemble,*,comparison=None,experiment=None,notify=None):
    """Directly differentiate and verify the same score used for the call."""
    if experiment is not None:
        experiment.clear()
    import torch
    torch.set_num_threads(4)
    from cortex.inference import Ensemble
    if ensemble is None:
        card=json.loads((ROOT/'weights'/'release.json').read_text())
        ensemble=Ensemble.load(ROOT/'weights'/'candidate.pt',card['sha256'])
        check(card['arm']==ensemble.arm and card['version']=='WHV-P1','Model version mismatch.')
    check(ensemble.arm in ('D','E'),'A full-volume research model is required.')
    x=case.features if ensemble.arm=='E' else case.features[:1]
    expl=ensemble.explain(x)
    info=dict(version='WHV-P1',arm=ensemble.arm,target='AD' if expl.called_ad else 'CN',
              p=expl.probability,threshold=expl.threshold,layer=list(expl.layer),
              step=float(case.projector.grid[0,0]),error=expl.error,identity=ensemble.fingerprint[:12])
    mask=display_mask(case.features[1])
    # The displayed overlay excludes background. Report the share of positive
    # map mass on model cells without any segmented brain tissue, before clipping.
    full=expl.target()
    mass=float(full.sum(dtype='d'))
    if np.any(mask):
        info['positiveFraction']=float(np.mean(full[mask]>1e-12))
    if mass>1e-12:
        info['outside']=float(full[~mask].sum(dtype='d')/mass)
    if ensemble.arm=='E' and isinstance(ensemble,Ensemble):
        from cortex.readout import explain_readout
        info['readout']=explain_readout(ensemble,x,expl.probability)
        from cortex.cutoff import local
        calibration=local(ensemble,expl)
        if calibration is not None:
            info['cutoff']=calibration
    if isinstance(ensemble,Ensemble):
        info['members']=member_sensitivity(expl,ensemble)
        from cortex.sensitivity import source_profile
        try:
            profile=source_profile(ensemble,case,structures.original_labels,expl.probability)
            if profile['active']:
                info['profile']=profile
        except (ValueError,RuntimeError,FloatingPointError):
            # A failed or flat intensity trace does not invalidate a verified
            # prediction. It cannot be replaced with interpolated heat values.
            pass
    support=expl.display(mask)
    if support is None:
        return info,None,None
    # A single score-conditioned field in physical scan space. Statistics use
    # positive raw support before percentile clipping for the display.
    raw=structures.to_display(expl.target(),case)
    view=structures.to_display(support,case)
    raw[structures.labels==0]=0
    view[structures.labels==0]=0
    if not np.isfinite(view).all() or np.max(view)<1e-7 or raw.max()<=0:
        return info,None,None
    info['peak']=[int(i) for i in np.unravel_index(raw.argmax(),raw.shape)]
    if comparison is not None and isinstance(ensemble,Ensemble) and ensemble.arm=='E':
        try:
            from cortex.map_comparison import alternatives
            comparison.update(alternatives(ensemble,case,structures,expl,mask))
        except (ValueError,RuntimeError,ArithmeticError,ImportError,TypeError,IndexError):
            # Alternative readouts are optional. A failed verification can
            # never replace the score, original field or positive-map tests.
            comparison.clear()
            comparison['unavailable']=True
    if experiment is not None and ensemble.arm=='E' and isinstance(ensemble,Ensemble):
        if notify is not None:
            notify('Comparing changes in highlighted and matched areas',72)
        experiment.update(map_test(ensemble,x,expl,comparison,case.projector,
                                   getattr(structures,'display_frame',None)))
    return info,np.rint(np.clip(view,0,1)*255).astype('u1'),raw


def basic_meta(source,transform,mode):
    return dict(source=source,mode=mode,step=1.,transform=transform.tolist(),
                inverse=np.linalg.inv(transform).tolist(),warnings=[],analysis=None,coverage=None,
                heat=False,anatomy=False)


def simple(raw,matrix,source,warning):
    """Preserve inspection when only a single frame or an unsupported volume is present."""
    original=as_byte(raw)
    if matrix is None:
        display,transform,mode=original,np.eye(4),'flat'
    else:
        aligned,new=display_grid(raw,matrix)
        display,transform,mode=as_byte(aligned),np.linalg.solve(new,matrix),'view'
    meta=basic_meta(source,transform,mode)
    meta['warnings'].extend([warning] if isinstance(warning,str) else warning)
    z=np.zeros_like(display)
    return package(meta,original,display,z,z,z,{},{})


def build(payload,series=None,notify=lambda *_:None,*,ensemble=None,detail=True,template_cache=True,illustrate=False):
    notify('Checking files and spatial order',5)
    raw,matrix,source=read_scan(payload,series)
    if matrix is None:
        return simple(raw,None,source,'Single image preview. Add the complete 3D T1 series to run an analysis.')
    reasons=source.get('inspection',[])
    is_template=public_geometry(raw,matrix)
    cached=ROOT/'demo'/'reference.gz'
    # All encodings of our demonstration volume derive from the same public atlas.
    # The existing template mode never returns a personal score.
    if reasons and not (is_template and reasons==['derived']):
        if ORIGINAL_ONLY.intersection(reasons):
            matrix=None
            source={**source,'flat':True}
        return simple(raw,matrix,source,[WARNINGS[k] for k in reasons])
    if is_template and template_cache and cached.is_file():
        notify('Matched the public MNI152 template',92)
        return cached.read_bytes()
    if source.get('explicit_2d') or min(raw.shape)<64:
        return simple(raw,matrix,source,'This acquisition does not meet the whole-volume requirements. Select a 3D T1 series.')
    notify('Estimating brain structures',19)
    try:
        structures=isolate(raw,matrix)
    except (RuntimeError,ValueError,ImportError,OSError):
        return simple(raw,matrix,source,'Anatomy could not be verified. Check scan coverage, contrast and the local segmentation model.')
    mode='template' if is_template else 'scan'
    meta=basic_meta(source,structures.original_to_display(),mode)
    meta['anatomy']=True
    labels,names=structures.labels,structures.names
    heat,heat_raw=None,None
    comparison={}
    experiment={}
    notify('Verifying full slice coverage',53)
    if is_template:
        meta['warnings'].append('Public MNI152 population average. No individual classification is available.')
    if not is_template or illustrate:
        try:
            case=prepare(raw,structures.original_labels,matrix)
            meta['coverage']=case.coverage
            meta['metrics']={'ml':case.metrics['ml']}
            notify('Scoring the complete volume and checking the heatmap',63)
            try:
                info,heat,heat_raw=scores(case,structures,ensemble,comparison=comparison,
                                          experiment=experiment,notify=notify)
                if heat is not None and experiment:
                    meta['experiment']=experiment
                if comparison and not comparison.get('views'):
                    meta['comparisonUnavailable']=True
                if is_template:
                    # Non-patient example. Never expose a threshold, probability or diagnosis.
                    meta['illustration']={k:info[k] for k in ('target','arm','layer','identity','peak','error','outside','profile') if k in info}
                else:
                    meta['analysis']=info
                meta['heat']=heat is not None
                if heat is None:
                    meta['warnings'].append('No usable positive map for this decision. The overlay is hidden.')
            except (OSError,RuntimeError,ImportError,KeyError,ValueError,TypeError):
                meta['warnings'].append('Prediction unavailable. Check local weights, model integrity and explanation parity.')
            del case
        except ValueError as err:
            # prepare() emits fixed technical reasons only, never DICOM strings.
            meta['warnings'].append(str(err))
    display=structures.display
    if heat is None:
        heat=np.zeros_like(display)
    extra,extra_names=np.zeros_like(labels),{}
    if detail:
        notify('Identifying cortical regions',73)
        try:
            from cortex.parcels import parcellate
            extra,extra_names,_=parcellate(display,labels,1.)
        except Exception:
            meta['warnings'].append('Fine cortical labels unavailable. The primary anatomy is still shown.')
    notify('Building anatomical surfaces and linked views',89)
    return package(meta,as_byte(raw),display,labels,heat,extra,names,extra_names,heat_raw,
                   comparison=comparison if meta.get('heat') else None)


def decode(payload):
    """Local verification helper for versions 2 and 3."""
    raw=gzip.decompress(payload)
    size=struct.unpack_from('<I',raw)[0]
    meta=json.loads(raw[4:4+size])
    pos=4+size
    arrays={}
    for name in ('original','display','labels','heat','detail'):
        dims=meta['original' if name=='original' else 'dims']
        count=int(np.prod(dims))
        arrays[name]=np.frombuffer(raw,'u1',count,pos).reshape(dims)
        pos+=count
    for r in [*meta['regions'],*meta['parcels']]:
        pos+=8*r['n']+12*r['nf']
    check(meta['format'] in (2,3) and (meta['format']==3)==('comparison' in meta),
          'Invalid scene version.')
    if meta['format']==3:
        views=meta['comparison']['views']
        check(1<=len(views)<=2 and meta['heat'],'Invalid comparison count.')
        for v in views:
            name=v['key']
            check(name in ('foreground','tissue') and name not in arrays and
                  len(v['shares'])==len(meta['regions'])+len(meta['parcels']),'Invalid comparison.')
            count=int(np.prod(meta['dims']))
            arrays[name]=np.frombuffer(raw,'u1',count,pos).reshape(meta['dims'])
            pos+=count
    check(pos==len(raw),'Scene length mismatch.')
    return meta,arrays
