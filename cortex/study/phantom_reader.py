"""WHV-V5. Full nonhuman scanner-export replay. No model or anatomy tools."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import zipfile

import numpy as np
import pydicom
import SimpleITK as sitk

from cortex import dicom_io
from cortex.study import phantom_source as src,phantom_geometry as ref
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest


def classify(meta,frame):
    if frame is None:
        require(meta['flat'] and meta['slices']==1,'Unexpected flat image')
        return 'single'
    return 'restricted' if meta['inspection'] else 'volume'


def outcome(z,group):
    try:
        values,matrix,meta=dicom_io.read_scan(src.zip_memory(z,group))
    except dicom_io.SeriesSelectionRequired as e:
        return 'choose',len(e.choices),None
    except dicom_io.DicomError as e:
        # The error text is compared transiently. Only fixed keys are saved.
        return 'rejected',str(e),None
    status=classify(meta,matrix)
    return status,None,(values,matrix,meta)


def perturb(z,ordered):
    n=len(ordered)
    require(n>=3, 'Interior object required')
    j=n//2
    drop=ordered[:j]+ordered[j+1:]
    extra=ordered+[ordered[j]]
    return {k:outcome(z,v)[0] for k,v in (('removed',drop),('repeated',extra))}


def equivalent(first,second):
    s,_,a=first
    if s!=second[0]:
        return False
    b=second[2]
    if a is None:
        return b is None
    if b is None or a[2]!=b[2] or not np.array_equal(a[0],b[0]):
        return False
    return a[1] is b[1] if a[1] is None or b[1] is None else np.array_equal(a[1],b[1])


def reason(message):
    for phrase,key in (('Mixed participants','linkage'), ('time points','timing'),
            ('Repeated','repeat'),('Duplicate slice','coincident'),('Missing slices','irregular'),
            ('position','position'),('orientation','orientation'),('spacing','spacing'),
            ('gap between','gap'),('brain MRI','scope'),('identifiers','duplicate'),
            ('field of view','extent'),('Field of view','extent'),('magnitude','component'),
            ('MONOCHROME','encoding'), ('contrast','contrast')):
        if phrase in message:
            return key
    return 'other'


def evaluate(z,group,folder):
    first=outcome(z,group)
    second=outcome(z,list(reversed(group)))
    status,why,answer=first
    r=dict(status=status,planes=len(group),invariant=equivalent(first,second))
    if status=='rejected':
        r.update(reason=reason(why),changed_message=(second[0]=='rejected' and second[1]!=why))
    del second
    if status=='rejected':
        return r
    elif status in ('volume','restricted'):
        values,frame,meta=answer
        require(values.shape[0]==len(group)==meta['slices'],'Unexpected source count')
        detail,ordered=ref.check(z,group,folder,values,frame)
        r.update(detail=detail,flags=meta['inspection'])
        if len(ordered)>=3:
            r['edits']=perturb(z,ordered)
    return r


def summarize(rows,stats):
    require(len(rows)==stats['series'] and sum(r['planes'] for r in rows)==stats['planes'],
            'Incomplete results')
    result=dict(**stats,outputs=dict(Counter(r['status'] for r in rows)),
                stable=sum(r['invariant'] for r in rows),
                changed_message=sum(r.get('changed_message',False) for r in rows),
                rejected=dict(Counter(r['reason'] for r in rows if 'reason' in r)),
                flags=dict(Counter(k for r in rows for k in r.get('flags',()))))
    details=[r['detail'] for r in rows if 'detail' in r]
    require(len(details)==sum(r['status'] in ('volume','restricted') for r in rows),
            'Incomplete geometry comparisons')
    result['planes_checked']=sum(r['planes'] for r in rows if 'detail' in r)
    result['checked']=len(details)
    result['voxels']=sum(d['voxels'] for d in details)
    result['disagreement']=sum(d['disagreement'] for d in details)
    result['frame_failures']=sum(d['max_corner_mm']>.1 for d in details)
    result['inside_failures']=sum(d['max_intermediate_mm']>.1 for d in details)
    for key in ('max_corner_mm','max_intermediate_mm','max_absolute'):
        result[key]=max((d[key] for d in details),default=None)
    edits=[r['edits'] for r in rows if 'edits' in r]
    require(len(edits)==sum('detail' in r and r['planes']>=3 for r in rows),'Missing intervention')
    result['edits']={k:dict(Counter(r[k] for r in edits)) for k in ('removed','repeated')}
    return result


def postcheck(summary):
    for value in summary.values():
        require(value['stable']==value['series'] and not value['outputs'].get('choose'),
                'File order or within-series assignment requires review')
        require(not value['disagreement'] and not value['frame_failures'] and not value['inside_failures'],
                'Physical or decoding discrepancy requires review')
        require(all(set(v)<={'restricted','rejected'} for v in value['edits'].values()),
                'Edited input requires review')


def evaluate_set(z,items,key,folder):
    groups,vendors,stats=src.groups(z,items,key)
    require(stats['storage']=={'classic':stats['images']} and stats['planes']==stats['images'],
            'Independent single-frame procedure does not cover this input')
    rows=[]
    for group in groups:
        rows.append(evaluate(z,group,folder))
        if len(rows)%5==0:
            print('V5 · scanner set',key,len(rows),'of',len(groups),flush=True)
    summary=summarize(rows,stats)
    whole,why,_=outcome(z,[o for group in groups for o in group])
    summary['whole']=dict(status=whole,choices=why if whole=='choose' else None)
    if whole=='choose':
        require(why==len(groups),'Missing selectable series')
    return summary,vendors


def run(root):
    folder=src.folder(root)
    private(folder)
    start=src.method()
    output={}
    supplier=set()
    with zipfile.ZipFile(folder/'upstream.zip') as z:
        items=src.inventory(z)
        src.verify(z,items)
        for k in src.N:
            output[k],companies=evaluate_set(z,items,k,folder)
            supplier.update(companies)
    require(start==src.method(), 'Method changed during comparison')
    doc=dict(method=start,reader_program=digest(Path(__file__)),
             geometry_program=digest(Path(ref.__file__)),manufacturers=len(supplier),
             versions=dict(sitk=sitk.Version_VersionString(),pydicom=pydicom.__version__,
                           numpy=np.__version__),results=output)
    path=folder/'summary.json'
    require(not path.is_symlink() and (not path.exists() or read(path)==doc),
            'Do not replace prior verification')
    if not path.exists():
        write_json(path,doc)
    require(doc==read(path),'Report changed')
    postcheck(output)
    print('V5 · checked file order, GDCM reconstruction, edits and series selection')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
