"""Create only the public example. Never save uploaded scenes."""
from pathlib import Path
import hashlib
import argparse
from cortex.dicom_io import read_scan
from cortex.scene import ROOT, TEMPLATE, build, decode, check
import numpy as np


def reference(illustrate=True):
    payload=(ROOT/'demo/template.zip').read_bytes()
    raw,matrix,header=read_scan(payload)
    check(header['slices']==189 and raw.shape==(189,233,197) and
          hashlib.sha256(raw.tobytes()).hexdigest()==TEMPLATE and
          np.allclose(matrix,np.diag([1.,-1.,-1.,1.]),atol=1e-5),
          'Only the known MNI152 reference is permitted.')
    result=build(payload,notify=lambda s,n:print(n,s,flush=True),
                 template_cache=False,illustrate=illustrate)
    meta,arrays=decode(result)
    check(meta['mode']=='template' and meta['analysis'] is None and meta['anatomy'] and
          len(meta['regions'])>=28 and len(meta['parcels'])>=60,'Reference failed')
    if illustrate:
        check('illustration' in meta and 'p' not in meta['illustration'] and
              meta['coverage']['brain']==meta['coverage']['covered'],'Missing example model')
        check(np.any(arrays['heat'])==meta['heat'],'Unexpected heatmap')
        test=meta.get('experiment',{})
        check(test.get('version')=='WHV-E3' and 'original' in test.get('views',{})
              and all('effects' in v or 'unavailable' in v for v in test['views'].values()),
              'Missing public map experiment')
    print('Public example',meta['original'],len(meta['regions']),len(meta['parcels']),
          '3D illustration',meta['heat'],flush=True)
    path=ROOT/'demo/reference.gz'
    tmp=path.with_suffix('.tmp')
    tmp.write_bytes(result)
    tmp.replace(path)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--anatomy-only',action='store_true')
    reference(not cli.parse_args().anatomy_only)
