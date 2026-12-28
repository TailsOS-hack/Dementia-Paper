"""Convert the previous public MNI educational scene to a sparse overlay.
Only the exact known public resource is accepted. No diagnostic inference.
"""
from pathlib import Path
import gzip
import json
import struct
import hashlib
import numpy as np
from cortex.scene import basic_meta, check


def convert(payload):
    check(hashlib.sha256(payload).hexdigest()=='58198bae96b8e8e8a386dd1dbe7ac2a3f0385f601c1a4574c2836a9522916355',
          'Only the reviewed public legacy reference is supported.')
    raw=gzip.decompress(payload)
    n=struct.unpack('<I',raw[:4])[0]
    data=json.loads(raw[4:4+n])
    z,y,x=data['dims']
    pos=4+n
    size=z*y*x
    display=raw[pos:pos+size]
    labels=raw[pos+size:pos+size*2]
    pos+=2*size
    heat=np.zeros((z,y,x),'u1')
    heat[data['indices']]=np.frombuffer(raw,'u1',9*y*x,pos).reshape(9,y,x)
    pos+=9*y*x
    blocks=[]
    for layer in ('regions','parcels'):
        if layer=='parcels':
            detail=raw[pos:pos+size]
            pos+=size
        for r in data[layer]:
            step=r['n']*8+r['nf']*12
            blocks.append(raw[pos:pos+step])
            pos+=step
            r['contribution']=r['overlap']
    check(pos==len(raw),'Unexpected legacy scene length.')
    src=dict(slices=z,source_spacing_mm=[1.5]*3,oblique=False,columns=x,rows=y,modality='MR')
    meta=basic_meta(src,np.eye(4),'legacy')
    meta.update(format=2,step=1.5,dims=[z,y,x],original=[z,y,x],regions=data['regions'],
                parcels=data['parcels'],heat=True,anatomy=True,indices=data['indices'],
                warnings=['Archived MNI152 example. Only nine planes have attribution. The 127 views are resampled.'])
    info=json.dumps(meta,separators=(',',':'),ensure_ascii=False).encode()
    return gzip.compress(struct.pack('<I',len(info))+info+display*2+labels+heat.tobytes()+detail+b''.join(blocks),mtime=0)
