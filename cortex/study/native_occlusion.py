"""WHV-X2. Local blur on 1 mm source MRI, with fresh segmentation for every edit."""
from __future__ import annotations
from collections import Counter
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from cortex import anatomy,geometry,inference,networks,readout,scan
from cortex.study import attribution as xi,fit,freeze,prepare
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


CONDITIONS = ('top','random','low')
SIGMAS = (3.,1.5)


def matches(x,signed,index):
    require(x.shape[1:]==signed.shape and np.isfinite(signed).all(),'Invalid signed map')
    blocks = xi.Blocks(x,signed)
    top = blocks.highest(.10)
    if top is None:
        return None
    rng = np.random.default_rng(68257+index)
    out = {'top':(blocks.mask(top),dict(fraction=blocks.fraction(top)))}
    for k in CONDITIONS[1:]:
        other,report = blocks.control(top,rng,low=(k=='low'))
        require(not np.intersect1d(top,other).size and len(other)==len(top),'Controls overlap target')
        out[k] = blocks.mask(other),report
    return out


def foreground_blur(raw,mask,sigma):
    require(sigma in SIGMAS and raw.ndim==3 and raw.shape==mask.shape and mask.dtype==bool
            and raw.dtype==np.float32 and np.isfinite(raw).all() and mask.any(),'Bad native image')
    scale = gaussian_filter(mask.astype('f'),sigma,mode='constant')
    blurred = gaussian_filter(raw*mask,sigma,mode='constant')
    return blurred/np.maximum(scale,1e-8)


def transfer(selection,grid,foreground):
    """Canonical SAR source is aligned at 1 mm. Do not use interpolated mask amplitudes."""
    require(selection.dtype==bool and foreground.dtype==bool and selection.ndim==foreground.ndim==3,
            'Invalid native support')
    area = geometry.reslice(selection.astype('u1'),grid,np.eye(4),foreground.shape,0)
    return (area>0)&foreground


def implant(raw,blurred,roi,mask):
    require(roi.dtype==mask.dtype==bool and raw.shape==roi.shape==blurred.shape==mask.shape
            and roi.any() and not (roi&~mask).any(),'Invalid edit geometry')
    taper = gaussian_filter(roi.astype('f'),1.,mode='constant')[roi]
    edited = raw.copy()
    delta = (blurred[roi]-raw[roi])*taper
    edited[roi] += delta
    change = np.abs(edited[roi]-raw[roi])
    n = int(mask.sum())
    require(np.isfinite(edited).all() and change.max()>0. and
            np.array_equal(edited[~roi],raw[~roi]),'Invalid localized intensity change')
    return edited,dict(native_fraction=float(roi.sum()/n),effective_fraction=float(taper.sum(dtype='d')/n),
                       changed_fraction=float(np.count_nonzero(change)/n),mean_amplitude=float(change.mean()),
                       mean_absolute_edit=float(change.sum(dtype='d')/n))


def fixed_labels(original,raw,foreground):
    metrics = original.metrics
    x = original.features.copy()
    scale = (raw-metrics['fluid'])/(metrics['white']-metrics['fluid'])
    x[0] = original.projector.push(np.clip(scale,-.25,1.50).astype('f')*foreground)
    return x


def changes(labels,fresh,roi):
    require(labels.shape==fresh.shape==roi.shape and roi.dtype==bool and roi.any(),'Wrong label shapes')
    diff = labels!=fresh
    union = (labels>0)|(fresh>0)
    inside,outside = roi&union,~roi&union
    require(inside.any() and outside.any(),'Missing comparison tissue')
    return dict(label_change_inside=float(diff[inside].mean()),label_change_outside=float(diff[outside].mean()),
                outside_share=float(diff[outside].sum()/diff.sum()) if diff.any() else None,
                volume_change_ml=float((int((fresh>0).sum())-int((labels>0).sum()))/1000.))


def response(net,base_prob,base_parts,x):
    value = float(net.predict(x)[0][0])
    parts = readout.explain_readout(net,x,value)
    require(parts is not None,'Inconsistent score components')
    return dict(drop=base_prob-value,absolute=abs(base_prob-value),
                flip=int((base_prob>=net.threshold)!=(value>=net.threshold)),
                spatial=base_parts['spatial']-parts['spatial'],
                regional=base_parts['regional']-parts['regional'],
                absolute_regional=abs(base_parts['regional']-parts['regional']),
                absolute_spatial=abs(base_parts['spatial']-parts['spatial']))


def reference(root,i,r,j,net,old):
    path = root/'development'/f'case_{i:03}.npz'
    require(r['split']=='val' and not path.is_symlink() and digest(path)==r['cache'],'Wrong source')
    with np.load(path,allow_pickle=False) as a:
        raw,labels = a['volume'],a['labels']
        require(str(a['atlas'])==anatomy.MODEL_DIGEST and str(a['source'])==r['sha256']
                and hashlib.sha256(raw).hexdigest()==r['pixel'],'Corrupt source')
    original = geometry.prepare(raw,labels)
    x = original.features
    with fit.load_array(root/'tensors',i,r) as a:
        require(np.array_equal(x,a['x']) and np.array_equal(original.projector.grid,a['grid']),
                'Clean feature or location mismatch')
    require(np.array_equal(fixed_labels(original,raw,labels>0),x),'Clean intensity mismatch')
    base = net.explain(x)
    with np.load(root/'report/attribution'/f'E_{j:02}.npz',allow_pickle=False) as a:
        require(np.array_equal(a['signed'],base.signed),'Signed map replay differs')
    historic = old['models']['E']['probabilities'][j]
    require(abs(historic-base.probability)<=1e-6 and
            (historic>=net.threshold)==base.called_ad,'Clean score mismatch')
    parts = readout.explain_readout(net,x,base.probability)
    require(parts is not None,'Missing clean decomposition')
    return raw,labels,original,base,parts


def process(net,raw,labels,original,base,parts,blurred,target):
    selection,info = target
    foreground = labels>0
    roi = transfer(selection,original.projector.grid,foreground)
    if not roi.any():
        return dict(error='empty native projection',matching=info)
    variant,magnitudes = implant(raw,blurred,roi,foreground)
    direct = response(net,base.probability,parts,fixed_labels(original,variant,foreground))
    require(direct['absolute_regional']<=1e-6,'Fixed tissue branch changed')
    result = dict(matching=info,edit=magnitudes,fixed=direct,pixels=hashlib.sha256(variant).hexdigest())
    try:
        structures,case = scan.analyze(variant,np.eye(4))
    except ValueError as exc:
        return dict(result,error=str(exc)[:160])
    require(case.coverage['brain']==case.coverage['covered']>0 and
            original.coverage['acquired']==case.coverage['acquired'],'Incomplete native coverage')
    return dict(result,full=response(net,base.probability,parts,case.features),
                labels=changes(labels,structures.original_labels,roi))


def summary(rows):
    """Use all matched people for each contrast. Missing pairs retain their denominator."""
    def paired(fn):
        vals = []
        for r in rows:
            try:
                vals.append(fn(r))
            except KeyError:
                vals.append(None)
        return xi.summary(vals)
    out = dict(n=len(rows),missing_maps=sum('top' not in r for r in rows),conditions={})
    for name in CONDITIONS:
        values = [r[name] for r in rows if name in r]
        result = dict(planned=len(rows),processed=len(values),
                      failures=dict(Counter(v['error'] for v in values if 'error' in v)))
        for key in ('matching','edit','labels','fixed','full'):
            fields = sorted({k for v in values for k in v.get(key,{})})
            result[key] = {f:paired(lambda r:r[name][key][f]) for f in fields}
        out['conditions'][name] = result
    for other in CONDITIONS[1:]:
        contrast = {}
        for value in ('drop','absolute'):
            def difference(r,path):
                return r['top'][path][value]-r[other][path][value]
            for path in ('fixed','full'):
                contrast[path+'_'+value] = paired(lambda r:difference(r,path))
            contrast['full_minus_fixed_'+value] = paired(lambda r:difference(r,'full')-difference(r,'fixed'))
        out['top_minus_'+other] = contrast
    return out


def method(root):
    files = [fit,freeze,xi,scan,anatomy,geometry,networks,inference,readout,prepare]
    return dict(version='WHV-X2',code=digest(Path(__file__)),pilot=digest(root/'run/lock.json'),
                report=digest(root/'report/validation.json'),tensors=digest(root/'tensors/index.json'),
                atlas=anatomy.MODEL_DIGEST,sources={m.__name__:digest(Path(m.__file__)) for m in files})


def run(root):
    out = root/'native-occlusion'
    private(out)
    # Match P1's validation replay exactly, including reduction order.
    torch.set_num_threads(4)
    proof = freeze.verify_lock(root/'tensors',root/'run')
    old = read(root/'report/validation.json')
    require(old['lock']==digest(root/'run/lock.json') and proof['candidate']=='E','Wrong study')
    net = inference.Ensemble.load(root/'run/frozen/E.pt',proof['arms']['E']['sha256'])
    rows = [(i,r) for i,r in enumerate(fit.manifest(root/'tensors')) if r['split']=='val']
    require(len(rows)==11,'Wrong evaluation population')
    sig = method(root)
    if not (out/'method.json').exists():
        write_json(out/'method.json',sig)
    require(read(out/'method.json')==sig,'Changed native occlusion method')
    seal = digest(out/'method.json')
    groups = {str(s):[] for s in SIGMAS}
    seen = set()
    for j,(i,r) in enumerate(rows):
        start = time.monotonic()
        raw,labels,original,base,parts = reference(root,i,r,j,net,old)
        plan = matches(original.features,base.signed,i)
        for sigma in SIGMAS:
            records = {}
            if plan is not None:
                blurred = foreground_blur(raw,labels>0,sigma)
                for name,target in plan.items():
                    file = out/f'{i:03}-{sigma}-{name}.json'
                    identity = dict(source=r['cache'],i=i,sigma=sigma,condition=name,method=seal)
                    if not file.exists():
                        result = process(net,raw,labels,original,base,parts,blurred,target)
                        write_json(file,dict(identity=identity,result=result))
                    record = read(file)
                    require(record['identity']==identity,'Wrong intervention')
                    row = record['result']
                    if 'pixels' in row:
                        require(row['pixels'] not in seen,'Duplicate edit')
                        seen.add(row['pixels'])
                    records[name] = row
            groups[str(sigma)].append(records)
        print(f'Native occlusion · {j+1}/11 complete · {time.monotonic()-start:.1f} s',flush=True)
    require(sig==method(root),'Changed inputs during analysis')
    write_json(out/'summary.json',dict(method=sig,summary={k:summary(v) for k,v in groups.items()}))
    print('WHV-X2 complete. No alternate calibration or training.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
