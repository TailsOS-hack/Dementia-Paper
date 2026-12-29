"""WHV-L2. Verify original and display label grids without changing L1 calculations."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from cortex import anatomy,geometry,scan
from cortex.study import center_capture as native,brainlat_prepare as prep
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


FOLDER='center-space'
PLAN=native.PLAN.parent/'center-space.md'
ANALYZE=scan.analyze
NAMES=('intracranial',*geometry.CHANNELS[2:])


def method(root):
    return dict(plan=digest(PLAN),software=digest(Path(__file__)),upstream=native.method(root))


def location(directory,key):
    require(prep.release.ident(key),'Invalid capture reference')
    return directory/(key+'.npz')


def labels_ok(x):
    require(x.dtype==np.uint8 and x.ndim==3 and x.any() and
            set(np.flatnonzero(np.bincount(x.ravel())))<=set(anatomy.LABELS),
            'Wrong label values')


def check_grid(a,display,frame,source):
    labels_ok(a)
    labels_ok(display)
    geometry.verify(frame)
    # Apply exactly the same same-grid tolerance as geometry.display_grid.
    require(np.allclose(frame[:3,:3],np.eye(3),atol=1.e-6),'Display grid changed')
    geometry.verify(source)
    returned=geometry.reslice(display,frame,source,a.shape,0)
    require(np.array_equal(a,returned),'Different native labels after resampling')


def receive(folder,structures):
    image=structures.display
    display=structures.labels
    frame=structures.display_frame
    a=structures.original_labels
    affine=structures.original_frame
    check_grid(a,display,frame,affine)
    require(image.shape==display.shape and image.dtype==np.uint8,'Incomplete input grid')
    key=native.pixel_hash(a)
    path=location(folder,key)
    temporary=path.with_suffix('.pending')
    require(not path.is_symlink() and not temporary.is_symlink(),'Unexpected capture file')
    if not path.exists():
        require(not path.with_suffix('.json').exists(),'Previous display file disappeared')
        with temporary.open('wb') as f:
            np.savez_compressed(f,display=display)
        temporary.replace(path)
    receipt=dict(key=key,shape=list(display.shape),frame=frame.tolist(),source=affine.tolist(),
                 display=native.pixel_hash(display),image=native.pixel_hash(image),file=digest(path))
    native.store(path.with_suffix('.json'),receipt)
    archived,transform=load(folder,key,affine,receipt)
    require(np.array_equal(display,archived) and np.array_equal(frame,transform),
            'Display archive differs from captured field')
    return receipt


def load(folder,key,affine,receipt):
    path=location(folder,key)
    log=path.with_suffix('.json')
    require(not folder.is_symlink() and not path.is_symlink() and not log.is_symlink() and
            path.is_file() and path.stat().st_size<100_000_000 and log.is_file() and
            receipt==read(log) and key==receipt['key'] and digest(path)==receipt['file'] and
            receipt['source']==affine.tolist(),'Display receipt changed')
    with np.load(path,allow_pickle=False) as z:
        require(z.files==['display'],'Unexpected array')
        display=z['display']
    require(receipt['shape']==list(display.shape) and native.pixel_hash(display)==receipt['display'],
            'Changed display field')
    return display,np.asarray(receipt['frame'],'d')


@contextmanager
def observe(folder):
    require(scan.analyze is ANALYZE and prep.scan is scan and not folder.is_symlink(),
            'Conflicting capture environment')

    def wrapper(raw,affine):
        # Unsupported scans still follow the pre-existing preparation failure path.
        result=ANALYZE(raw,affine)
        try:
            structures=result[0]
            require(np.array_equal(affine,structures.original_frame) and
                    raw.shape==structures.original_labels.shape,'Changed incoming coordinates')
            receive(folder,structures)
        except Exception as issue:
            # The outer QC routine catches ValueError for failed anatomy. An archive
            # failure is an execution error and must never enter that denominator.
            raise RuntimeError('Display capture failed. Stop and verify the recording.') from issue
        return result

    scan.analyze=wrapper
    try:
        yield
    finally:
        scan.analyze=ANALYZE


def prior(row):
    return row['origin']['center']=='Besga'


def fields(root,rows):
    folder=root/FOLDER/'fields'
    expected={r['segmentation'] for r in rows if r['accepted'] and not prior(r)}
    require(not folder.is_symlink() and {f.stem for f in folder.glob('*.npz')}==expected==
            {f.stem for f in folder.glob('*.json')},'Differs from supported new acquisitions')
    items=[]
    for row in rows:
        if not row['accepted']:
            items.append(None)
        elif prior(row):
            items.append(dict(key=row['segmentation'],identity=True))
        else:
            key=row['segmentation']
            f=location(folder,key)
            log=f.with_suffix('.json')
            require(not log.is_symlink() and not f.is_symlink(),'Unexpected saved link')
            receipt=read(log)
            require(receipt['key']==key and receipt['file']==digest(f),'Incorrect pairing')
            items.append(receipt)
    return items


def manifest(root,rows):
    require(len(rows)==prep.SIZE and all(i==r['i'] for i,r in enumerate(rows)),
            'Source order changed')
    return dict(method=method(root),labels=digest(root/native.FOLDER/'index.json'),
                records=fields(root,rows))


def prepare(root):
    dest=root/FOLDER
    folder=dest/'fields'
    private(dest)
    private(folder)
    require(not dest.is_symlink() and not folder.is_symlink(),'Unexpected storage location')
    initial=method(root)
    start=dest/'method.json'
    require(start.exists() or not (root/native.FOLDER/'method.json').exists(),
            'A fresh run is required for this observation')
    native.store(start,initial)
    with observe(folder):
        native.prepare(root)
    rows=prep.validate(root,verify=False)
    native.verify(root,rows)
    data=manifest(root,rows)
    require(data['method']==initial,'Capture method changed')
    native.store(dest/'index.json',data)
    print('L2 · verified',sum(r is not None for r in data['records']),
          'supported geometry records including original identity inputs',flush=True)


def verify(root):
    rows=prep.validate(root,verify=False)
    stamps=native.verify(root,rows)
    data=read(root/FOLDER/'index.json')
    require(read(root/FOLDER/'method.json')==data['method'] and data==manifest(root,rows),
            'Different display preparation receipt')
    return rows,stamps,data['records']


def pair(root,row,receipt,stamp):
    require(row['accepted'] and receipt['key']==stamp['key']==row['segmentation'],
            'Unmatched fields')
    a,affine,p,_=native.load(root/native.FOLDER/'fields',row,receipt)
    if prior(row):
        require(np.array_equal(affine,np.eye(4)) and stamp.get('identity') is True,
                'Expected a prior same-grid acquisition')
        display,frame=a,affine
    else:
        display,frame=load(root/FOLDER/'fields',row['segmentation'],affine,stamp)
    check_grid(a,display,frame,affine)
    return a,affine,display,frame,p.axis


def volumes(labels,frame):
    labels_ok(labels)
    geometry.verify(frame)
    counts=np.bincount(labels.ravel(),minlength=61)
    m=float(abs(np.linalg.det(frame[:3,:3])))
    n=int(counts[1:].sum())
    region=np.array([sum(counts[j] for j in group) for group in geometry.REGIONS],float)
    require(n>0 and region.sum()<=n,'Overlapping regions')
    return np.r_[n,region]*m,region/n


def changes(row,fields_pair):
    a,original,labels,frame,aligned=fields_pair
    volume,fraction=volumes(a,original)
    new,alt=volumes(labels,frame)
    equal=(a.shape==labels.shape and np.array_equal(original,frame))
    require(np.allclose(fraction,row['ratios'],atol=1.e-12,rtol=0.) and
            abs(row['metrics']['ml']-volume[0]/1000)<.1,'Different source measurements')
    if prior(row) or equal:
        require(equal and np.array_equal(a,labels) and np.array_equal(new,volume) and
                np.array_equal(alt,fraction),'Same-grid input changed')
    return dict(aligned=bool(aligned),same=bool(equal),native=volume.tolist(),
                display=new.tolist(),fractions=fraction.tolist(),alternate=alt.tolist())


def deltas(base,other):
    require(base.shape==other.shape and base.ndim==1 and len(base)>0 and
            np.isfinite([base,other]).all() and (base>=0).all() and (other>=0).all(),
            'Invalid regional pair')
    v=other-base
    size=np.abs(v)
    positive=base>0
    return dict(n=len(base),mean=float(v.mean()),mean_absolute=float(size.mean()),
                median=float(np.median(v)),p95=float(np.quantile(size,.95)),largest=float(size.max()),
                source_mean=float(base.mean()),source_sd=float(base.std(ddof=1)) if len(base)>1 else None,
                zero_source=int((~positive).sum()),zero_display=int((other==0).sum()),
                mean_absolute_relative=float(np.mean(size[positive]/base[positive]))
                if positive.any() else None)


def summary(values):
    ok=[x for x in values if x is not None]
    info=dict(planned=len(values),accepted=len(ok),failed=len(values)-len(ok),
              same=sum(x['same'] for x in ok),aligned=sum(x['aligned'] for x in ok))
    if not ok:
        return info
    for typ,names,key1,key2 in [('mm3',NAMES,'native','display'),
                                ('fraction',NAMES[1:],'fractions','alternate')]:
        a,b=[np.array([v[k] for v in ok]) for k in (key1,key2)]
        require(a.shape==b.shape==(len(ok),len(names)),'Invalid region count')
        info[typ]={name:deltas(a[:,i],b[:,i]) for i,name in enumerate(names)}
    return info


def compare(root):
    folder=root/FOLDER
    rows,stamps,items=verify(root)
    values=[]
    for row,identity,stamp in zip(rows,stamps,items,strict=True):
        if row['accepted']:
            result=changes(row,pair(root,row,identity,stamp))
        else:
            require(identity is None and stamp is None,'Expected empty failure record')
            result=None
        values.append(result)
        if len(values)%25==0:
            print('L2 · compared geometry',len(values),'of',len(rows),flush=True)
    require(verify(root)==(rows,stamps,items),'Input changed during comparison')
    subsets={k:summary([v for r,v in zip(rows,values,strict=True) if r['origin']['center']==k])
             for k in prep.GROUPS}
    by_angle={name:summary([v for v in values if v is not None and v['aligned']==aligned])
              for name,aligned in (('axis',True),('oblique',False))}
    totals=summary(values)
    require(sum(v['accepted'] for v in by_angle.values())==totals['accepted'] and
            sum(v['planned'] for v in subsets.values())==len(rows),'Incomplete comparison')
    data=dict(version=digest(folder/'index.json'),records=values,centers=subsets,
              overall=totals,orientations=by_angle)
    native.store(folder/'comparison.json',data)
    print('L2 · verified original and display anatomy',totals['accepted'],'of',len(rows),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('mode',choices=('prepare','compare'))
    opts=cli.parse_args()
    (prepare if opts.mode=='prepare' else compare)(opts.root)
