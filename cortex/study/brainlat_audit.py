"""WHV-L1 local audit. Compare canonical images using prior verified records only."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

from cortex import geometry
from cortex.study import brainlat_release as src, dallas_audit, norm_audit, overlap, quality_fit
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


PLAN=Path(__file__).resolve().parents[2]/'docs/whole-volume'
N=404
PLANNED={'COB':{0:45,1:22},'CLB':{0:75,1:107}}


def earlier(root):
    prior=norm_audit.validate(root,read(root/'norm/audit.json'))
    blocks=[*dallas_audit.earlier(root),quality_fit.fingerprints(read(root/'dallas/audit.json')['scans'])]
    blocks.extend(quality_fit.fingerprints(v) for v in prior.values())
    require(overlap.guard(blocks)==2532,'Unexpected earlier scan count')
    return [pair for rows,count in blocks for pair in rows]


def signature(root):
    location=root/'bl-development'
    return dict(revision=src.VERSION,archive=src.ARCHIVES,documents=src.TABLES,
                reference=digest(root/'norm/audit.json'),directory=digest(location/'tree.json'),
                plan={k:digest(PLAN/k) for k in ('brainlat-development.md','brainlat-screen.md')},
                method=digest(Path(__file__)),source=digest(Path(src.__file__)),
                frame=digest(Path(geometry.__file__)),canonical=digest(Path(overlap.__file__)))


def frame(image):
    """Require at least one coded frame, with a consistent second decoded affine."""
    hdr=image.header
    q=int(hdr['qform_code'])
    s=int(hdr['sform_code'])
    ok=max(q,s)>0 and np.allclose(image.get_qform(),image.get_sform(),atol=.02,rtol=0.)
    try:
        sizes=geometry.verify(image.affine)
        spacing=min(sizes)>=.4 and max(sizes)<=2 and min(image.shape)>=64
    except ValueError:
        spacing=False
    return dict(q=q,s=s,axes=bool(ok),spacing=bool(spacing),mm=hdr.get_xyzt_units()[0]=='mm',
                shape=list(map(int,image.shape)))


def verify_header(file):
    with file.open('rb') as stream:
        h=stream.read(352)
    require(len(h)==352 and not any(h[4:32]+h[148:252]+h[328:344]+h[348:352]),
            'Residual text or extensions')
    image=nib.load(file)
    require(image.ndim==3 and not image.header.extensions and
            image.dataobj.offset+int(np.prod(image.shape))*image.get_data_dtype().itemsize==
            file.stat().st_size,'Invalid 3D payload')
    return image


def field(row,receipt):
    return dict(index=row['index'],center=row['center'],source=row['archive'],
                equal=receipt['equal'],files=receipt['objects'],digest=receipt['clean'],
                verified=receipt['accepted'],real=row['real'])


def verify_file(folder,row):
    r=src.verify(row,folder)
    v=field(row,r)
    if r['accepted']:
        file=folder/f"{row['index']:04}.nii"
        im=verify_header(file)
        v.update(**frame(im),pixel=overlap.pixel(file))
    return v


def disposition(rows,past):
    """Keep all members of a duplicate cluster out, regardless of label or order."""
    raw=Counter(d for d,p in past)
    pixel=Counter(p for d,p in past)
    for r in rows:
        raw.update(set(r['files']))
        if r['verified']:
            pixel[r['pixel']]+=1
    values=[]
    for r in rows:
        problems=[]
        if not r['verified']:
            problems.append('copies')
        if any(raw[f]>1 for f in r['files']) or (r['verified'] and pixel[r['pixel']]>1):
            problems.append('duplicate')
        if r['real']:
            problems.append('component')
        if r['verified']:
            problems.extend(k for k in ('axes','spacing','mm') if not r[k])
        values.append(problems)
    return values


def validate(root,data):
    folder=root/'bl-development'
    images=folder/'images'
    require(data['method']==signature(root) and data['prior']==2532,'Changed audit')
    records=src.roster(folder)
    scans=data['scans']
    require(not images.is_symlink() and len(scans)==N==len(records) and
            len(list(images.glob('*.json')))==N and
            sum(r['verified'] for r in scans)==len(list(images.glob('*.nii'))),
            'Incomplete file audit')
    problems=disposition(scans,earlier(root))
    for current,v,issues in zip(records,scans,problems,strict=True):
        stamp=images/f"{current['index']:04}.json"
        require(not stamp.is_symlink() and digest(stamp)==v['receipt'],'Receipt changed')
        expect=field(current,read(stamp))
        require(all(v[k]==x for k,x in expect.items()) and v['issues']==issues and
                (not v['verified'] or (src.ident(v['pixel']) and len(v['shape'])==3)),
                'Audit link or disposition changed')
    select=[(r,v) for r,v in zip(records,scans,strict=True) if r['center'] in src.SELECTED]
    total=Counter((r['center'],r['y']) for r,v in select)
    require(total=={(c,y):n for c,values in PLANNED.items() for y,n in values.items()}
            and all(r['age'] is not None for r,v in select) and
            sum(r['real'] for r,v in select)==9,'Changed center assignment or metadata')
    # Reconstruct the smaller center first. Never use labels, predictions or image quality for order.
    return sorted(select,key=lambda pair:(src.SELECTED.index(pair[0]['center']),pair[0]['archive']))


def audit(root):
    folder=root/'bl-development'
    private(folder)
    inputs=signature(root)
    prior=earlier(root)
    records=src.roster(folder)
    scans=[]
    for row in records:
        fields=verify_file(folder/'images',row)
        fields['receipt']=digest(folder/'images'/f"{row['index']:04}.json")
        scans.append(fields)
        if len(scans)%25==0 or len(scans)==len(records):
            print('BrainLat integrity and geometry',len(scans),'of',N,flush=True)
    for v,flags in zip(scans,disposition(scans,prior),strict=True):
        v.update(issues=flags)
    data=dict(method=inputs,prior=len(prior),scans=scans)
    selected=validate(root,data)
    dest=folder/'audit.json'
    if dest.exists():
        require(read(dest)==data,'Earlier audit disagrees')
    else:
        write_json(dest,data)
    print('Canonical comparison complete. Planned records',len(selected),
          'candidates for anatomy',sum(not v['issues'] for r,v in selected))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    audit(cli.parse_args().root)
