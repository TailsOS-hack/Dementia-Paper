"""Check release links, all T1s, coordinates and exact cross-study overlap for G1."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import nibabel as nib
import numpy as np

from cortex.study import norm_fetch as src, dallas_audit, overlap, quality_fit as q
from cortex.study.cache import private, write_json
from cortex.study.mind_fetch import read_blob
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

N = 2265 + sum(info['scans'] for info in src.SOURCES.values())


def source(root,name):
    folder = root/'norm'/name
    meta = read(folder/'inventory.json')
    doi,entries,choices = src.metadata(folder,name)
    require(meta['source']==src.SOURCES[name] and meta['release']==doi,'Release mismatch')
    rows = meta['scans']
    for i,((path,link),entry) in enumerate(zip(choices,rows,strict=True)):
        require(entry['file']==f'{i:03}.nii.gz' and
                all(entry[k]==v for k,v in link.items()),'Linkage changed')
    return folder,rows,entries,choices


def pull(folder,entry,link,location,key):
    filename = entry['file']
    pointer = read_blob(folder/'pointers'/(filename+'.txt'),key)
    path = folder/'images'/filename
    require(dict(**src.verify(path,pointer),**link)==entry,'Content or roster changed')
    im = nib.load(path)
    hdr = im.header
    require(im.ndim==3 and hdr.get_xyzt_units()[0]=='mm' and
            not im.header.extensions,'Review dimensionality or unexpected metadata')
    axes = bool(int(hdr['qform_code']) and int(hdr['sform_code']) and
                np.allclose(im.get_qform(),im.get_sform(),atol=.02))
    require(location.startswith(link['participant']+'/anat/'),'Wrong modality')
    return dict(file=filename,digest=entry['digest'],pixel=overlap.pixel(path),axes=axes,
                planes=int(im.shape[-1]))


def method(root):
    return dict(source=digest(Path(src.__file__)),code=digest(Path(__file__)),
                canonical=digest(Path(overlap.__file__)),earlier=digest(root/'dallas/audit.json'),
                inventory={k:digest(root/'norm'/k/'inventory.json') for k in src.SOURCES})


def validate(root,record):
    require(record['method']==method(root),'Audit or source changed')
    dallas = dallas_audit.validate(root,read(root/'dallas/audit.json'))
    groups = [*dallas_audit.earlier(root),q.fingerprints(dallas)]
    for name in src.SOURCES:
        _,rows,_,_ = source(root,name)
        part = record['part'][name]
        for i,(scan,row) in enumerate(zip(part,rows,strict=True)):
            require(scan['file']==row['file']==f'{i:03}.nii.gz' and
                    scan['digest']==row['digest'],'Unmatched scan record')
        groups.append(q.fingerprints(part))
    require(overlap.guard(groups)==record['n']==N,'Incomplete duplicate audit')
    return record['part']


def audit(root):
    private(root/'norm')
    parts = {}
    for name in src.SOURCES:
        folder,rows,entries,paths = source(root,name)
        section = []
        for entry,(path,link) in zip(rows,paths,strict=True):
            section.append(pull(folder,entry,link,path,entries[path]))
            if len(section)%25==0:
                print(f'Checked {name} {len(section)}/{len(rows)}',flush=True)
        print(name,'geometry',dict(Counter(r['axes'] for r in section)),flush=True)
        parts[name] = section
    record = dict(part=parts,method=method(root),n=N)
    validate(root,record)
    dest = root/'norm/audit.json'
    if dest.exists():
        require(read(dest)==record,'Unexpected change in the source audit')
    else:
        write_json(dest,record)
    print(f'Checked {N} authorized acquisitions for exact file and pixel overlap.',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    audit(cli.parse_args().root)
