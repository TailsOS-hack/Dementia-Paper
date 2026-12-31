"""Re-read structural T1 headers with struct, reconstruct frames and verify WHV-V4."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
from itertools import product
import math
from pathlib import Path
import struct
import zipfile

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

from cortex import scan,geometry
from cortex.study import portable_release as rel
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest


def unpack(data):
    require(len(data)==348 and data[344:348]==b'n+1\0', 'Wrong header type')
    endian = '<' if data[:4]==struct.pack('<i',348) else '>'
    def get(fmt,i):
        return struct.unpack_from(endian+fmt,data,i)
    require(get('i',0)[0]==348 and (data[123]&7)==2 and get('h',40)[0]==3 and
            352<=get('f',108)[0]<math.inf, 'Unknown unit, rank or data offset')
    shape = get('3h',42)
    sign,*sp = get('4f',76)
    require(min(shape)>0 and max(shape)<=1024 and math.prod(shape)<=64_000_000 and
            all(0 < x <=10 for x in sp), 'Unsupported dimensions')
    q = s = None
    qc,sc = get('2h',252)
    require(qc in range(6) and sc in range(6), 'Unsupported transform')
    if sc:
        s = np.eye(4)
        s[:3,:] = np.reshape(get('12f',280),(3,4))
    if qc:
        require(sign in (-1,1), 'Invalid handedness')
        v = get('3f',256)
        delta = 1. - math.fsum(x*x for x in v)
        eps = 3*2**-23
        require(delta>=-eps,'Invalid rotation')
        a = math.sqrt(delta) if delta>eps else 0.
        q = np.eye(4)
        q[:3,:3] = Rotation.from_quat([*v,a]).as_matrix() @ np.diag([sp[0],sp[1],sp[2]*sign])
        q[:3,3] = get('3f',268)
    return shape,tuple(sp),q,s


def evaluate(shape,sp,q,s):
    """Independent physical check. No application gate or nibabel operations."""
    if q is None and s is None:
        return 'absent'
    for m in (q,s):
        if m is None:
            continue
        columns = [tuple(col) for col in m[:3,:3].T]
        size = [math.hypot(*v) for v in columns]
        if not np.isfinite(m).all() or any(
                not .2<=v<=10 or abs(v-u)>1.e-4 for u,v in zip(sp,size,strict=True)):
            return 'invalid'
        for i,j in ((0,1),(0,2),(1,2)):
            dot = math.fsum(a*b for a,b in zip(columns[i],columns[j],strict=True))
            if abs(dot)>2e-4*size[i]*size[j]:
                return 'invalid'
    if s is not None and q is not None:
        for pt in product(*[(0,n-1) for n in shape]):
            p = (*pt,1)
            if math.dist(q@p,s@p)>.02:
                return 'ambiguous'
    return 'reached' if min(shape)>=64 and all(.4<=v<=2 for v in size) else 'blocked'


def check(data):
    grid = rel.parse(data)
    shape,spacing,q,s = unpack(data)
    require(shape==grid.shape and spacing==grid.spacing, 'Independent dimensions differ')
    for x,y in ((grid.s,s),(grid.q,q)):
        require((x is None)==(y is None),'Different forms')
        if y is not None:
            require(np.allclose(x,y,rtol=0,atol=2e-6),'Different frame reconstructions')
    outcome = evaluate(shape,spacing,q,s)
    require(outcome==rel.result(grid),'Different entry decision')
    if outcome in ('blocked','reached'):
        frame = s if s is not None else q
        codes = nib.aff2axcodes(frame)
        require(len(codes)==3 and None not in codes,'Unresolved orientation')
        for j,code in enumerate(codes):
            vec = frame[:3,j]
            k = int(abs(vec).argmax())
            require(code=='LRPAIS'[2*k+int(vec[k]>0)], 'Review oblique orientation')
    return outcome


def confirm(path):
    out = {k:Counter() for k in rel.GROUPS}
    sessions=set()
    pairs={k:set() for k in rel.GROUPS[1:]}
    names=set()
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            file = Path(item.filename)
            if file.parent.name!='anat' or not file.name.endswith('_T1w.nii.gz'):
                continue
            require(item.filename not in names,'Duplicate entry')
            names.add(item.filename)
            prefix = file.name.split('_')
            if len(prefix)==4 and prefix[-2]=='run-1':
                group='portable'
                key = (file.parents[2].name,file.parents[1].name)
                require(file.parents[3].name=='64mT data' and tuple(prefix[:2])==key and
                        key not in sessions,'Unresolved session')
                sessions.add(key)
            else:
                require(len(prefix)==3 and file.parents[2].name=='3T data' and
                        file.parents[1].name==prefix[0] and prefix[1] in ('acq-highres','acq-lowres'),
                        'Unresolved paired protocol')
                group=prefix[1][4:]
                require(prefix[0] not in pairs[group],'Duplicate protocol member')
                pairs[group].add(prefix[0])
            with z.open(item) as stream, gzip.GzipFile(fileobj=stream,mode='rb') as f:
                data = f.read(348)
            out[group][check(data)] += 1
        require(names=={item.filename for _,item in rel.directory(z.infolist())[0]},
                'Different structural selection')
    require(len(sessions)==86 and pairs['lowres']==pairs['highres'] and len(pairs['highres'])==11,
            'Review session coverage')
    return dict(release=rel.SOURCE,low_field_folders=len({k[0] for k in sessions}),protocols=out)


def run(root):
    path = rel.source(root)
    private(path.parent)
    first = rel.collect(path)
    other = confirm(path)
    require(first==other, 'Different summaries')
    prior = [Path(mod.__file__) for mod in (rel,scan,geometry)]
    files = [*prior,Path(__file__),Path(rel.__file__).resolve().parents[2]/'docs/whole-volume/portable-resolution.md']
    summary = dict(**first,programs={p.name:digest(p) for p in files})
    receipt = path.parent/'recheck.json'
    require(not receipt.is_symlink() and (not receipt.exists() or read(receipt)==summary),
            'Keep previous result and review separately')
    if not receipt.exists():
        write_json(receipt,summary)
    require(read(receipt)==summary,'Changed review receipt')
    print('V4 · independently verified',sum(sum(d.values()) for d in other['protocols'].values()),
          'structural T1 headers. No participant images decoded.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
