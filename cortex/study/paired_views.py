"""WHV-P2 engineering views. Start with the private 1 mm Besga development cache.

Only the 32 original training images can enter the train branch. The assessment
branch additionally requires a verified seal on all fitted models and cutoffs.
Each image is processed again, including the anatomy estimation.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from scipy import fft, ndimage

from cortex import anatomy, geometry, scan
from cortex.study import fit, prepare
from cortex.study.cache import private, write_json
from cortex.study.freeze import verify_lock
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

VERSION = 'WHV-P2'
TRAIN = ('ramp','smooth')
TEST = ('field','resolution','motion')
SEEDS = {name:index for index,name in enumerate(TRAIN+TEST,1)}


def motion(volume,mask):
    """Two-pixel translation for symmetric bands of phase-encoding lines.

    The displaced version has zero padding. No anatomy may move out of the
    matrix. This magnitude reconstruction is a synthetic approximation.
    """
    require(volume.shape==mask.shape and not np.any(mask[:,:,-2:]),'Motion would crop tissue')
    displaced = np.zeros_like(volume)
    displaced[:,:,2:] = volume[:,:,:-2]
    n = volume.shape[1]
    radius = np.abs(fft.fftfreq(n))
    line = ((radius>=.018)&(radius<.050))|((radius>=.095)&(radius<.18))
    require(not line[0] and line.any() and (line[1:]==line[:0:-1]).all(),'Invalid motion frequencies')
    original = fft.rfftn(volume,workers=1)
    shifted = fft.rfftn(displaced,workers=1)
    original[:,line,:] = shifted[:,line,:]
    return np.abs(fft.irfftn(original,s=volume.shape,workers=1))


def perturb(volume,mask,view,index):
    require(view in SEEDS and volume.ndim==3 and mask.shape==volume.shape and mask.any() and
            np.isfinite(volume).all(),'Invalid source or variant')
    image = np.asarray(volume,'f')
    if view in ('smooth','resolution'):
        sigma = .7 if view=='smooth' else (1.1,.35,.35)
        variant = ndimage.gaussian_filter(image,sigma,mode='nearest')
    elif view=='motion':
        variant = motion(image,mask)
    else:
        rng = np.random.Generator(np.random.PCG64(102530+1000*SEEDS[view]+index))
        lo,hi = np.percentile(image,[.2,99.9])
        require(hi>lo,'Insufficient signal')
        z,y,x = [np.linspace(-1,1,v,dtype='f') for v in image.shape]
        if view=='ramp':
            field = 1+.18*x
            noise = .012
        else:
            field = 1+.25*np.cos(2.1*x+.3)*np.sin(2.4*y[None,:,None]-.4)*np.cos(1.7*z[:,None,None])
            noise = .025
        sigma = np.float32(noise*(hi-lo))
        a = image*field + sigma*rng.standard_normal(image.shape,dtype='f')
        b = sigma*rng.standard_normal(image.shape,dtype='f')
        variant = np.hypot(a,b)
    require(variant.shape==image.shape and np.isfinite(variant).all() and np.ptp(variant)>0 and
            not np.array_equal(image,variant),'Unusable stress variant')
    return np.ascontiguousarray(variant,dtype='f')


def method(root,folder,group):
    require(group in ('train','assessment'),'Unplanned view group')
    verify_lock(root/'tensors',root/'run')
    key = dict(version=VERSION,code=digest(Path(__file__)),group=group,
               pilot=digest(root/'run/lock.json'),source=digest(root/'tensors/index.json'),
               atlas=anatomy.MODEL_DIGEST,modules={m.__name__:digest(Path(m.__file__)) for m in
                                               (anatomy,geometry,scan,prepare,fit)})
    if group=='assessment':
        from cortex.study.paired_seal import verify
        verify(root,folder)
        key['seal'] = digest(folder/'lock.json')
    return key


def process(src,out,index,view,ref):
    require(not src.is_symlink() and digest(src)==ref['cache'],'Changed development input')
    with np.load(src,allow_pickle=False) as data:
        raw,labels = data['volume'],data['labels']
        require(str(data['source'])==ref['sha256'] and str(data['atlas'])==anatomy.MODEL_DIGEST and
                hashlib.sha256(np.ascontiguousarray(raw)).hexdigest()==ref['pixel'],'Wrong original image')
    row = dict(i=index,view=view,source=ref['cache'],accepted=False)
    try:
        variant = perturb(raw,labels>0,view,index)
        del raw,labels
        row.update(pixel=hashlib.sha256(variant).hexdigest())
        structures,case = scan.analyze(variant,np.eye(4))
    except ValueError as exc:
        return dict(row,failure=str(exc)[:180])
    del structures,variant
    require(case.coverage['covered']==case.coverage['brain']>0 and
            case.coverage['acquired']==ref['coverage']['acquired'],'Lost original planes')
    tmp = out.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,x=case.features)
    tmp.replace(out)
    return dict(row,accepted=True,archive=digest(out),coverage=case.coverage)


def inspect(root,folder,group,build=False):
    out = folder/group
    private(out)
    signature = method(root,folder,group)
    if (out/'method.json').exists():
        require(read(out/'method.json')==signature,'Variant method changed')
    else:
        require(build,'Missing stress data')
        write_json(out/'method.json',signature)
    roster = fit.manifest(root/'tensors')
    variants = TRAIN if group=='train' else TEST
    needed = 64 if group=='train' else 129
    records = []
    seen = {v['pixel'] for v in roster}
    if group=='assessment':
        seen.update(q['pixel'] for q in read(folder/'train/index.json')['rows'] if 'pixel' in q)
    for i,r in enumerate(roster):
        if group=='train' and r['split']!='train':
            continue
        for view in variants:
            begin = time.monotonic()
            path = out/f'{view}-{i:03}.npz'
            status = path.with_suffix('.json')
            if not status.exists():
                require(build,'Incomplete variant set')
                source = root/'development'/f'case_{i:03}.npz'
                write_json(status,process(source,path,i,view,r))
            row = read(status)
            require(row['i']==i and row['view']==view and row['source']==r['cache'],'Changed linkage')
            if row['accepted']:
                require(digest(path)==row['archive'],'Changed variant tensor')
            if 'pixel' in row:
                require(row['pixel'] not in seen,'Duplicated variant')
                seen.add(row['pixel'])
            records.append(row)
            if build:
                print(f'P2 {group} · {len(records)}/{needed} · {time.monotonic()-begin:.1f} s',flush=True)
    require(len(records)==needed,'Missing views')
    summary = dict(method=signature,rows=records)
    index = out/'index.json'
    if not index.exists():
        require(build and method(root,folder,group)==signature,'Method changed during processing')
        write_json(index,summary)
    require(read(index)==summary,'View manifest changed')
    return records


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('group',choices=['train','assessment'])
    args = cli.parse_args()
    inspect(args.root,args.folder,args.group,True)
