"""WHV-V5 input. Public MR-BIAS calibration objects only, no participant images."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import zipfile
import warnings

import pydicom

from cortex.study.prepare import require,digest


UPSTREAM='e455051affc56e65157047bb0fe0e07c8299386b'
ROOT='mrbias-'+UPSTREAM+'/'
SOURCE='phantom-reader'
STUDY='435ac79cf9503235589aa002d35d41a6582a0010'
INVENTORY='4e32f3fd74c29370ca260fb73121d01c8d19e4aa09482bb6de256e3802d8ea13'
N={'A':532,'B':788,'C':1092}
READER={'dicom_io.py':'756e043460064f059f8e92a66152f93da01daa373c2326a4730477d22bd9a6e9',
        'series_scope.py':'9d8f9bcc2d0a7ad3c13e9d18f07b3527664379a5112f18be18a43a16247d1684',
        'lossless.py':'8c0b5ee54c6c050a19c5b5aaad83b2422d5536fa37911422b511914a947ea73a'}
TAGS=['StudyInstanceUID','SeriesInstanceUID','SOPClassUID','NumberOfFrames',
      'Manufacturer','PixelPaddingValue','PixelPaddingRangeLimit','RescaleSlope','RescaleIntercept']


def inventory(z):
    """Derive the pinned inventory even when the public source ZIP is repacked."""
    items={}
    counts=Counter()
    prefix=ROOT+'data/mrbias_testset_'
    for item in z.infolist():
        name=item.filename
        if not name.startswith(prefix) or item.is_dir() or name.endswith('/VERSION'):
            continue
        group=name[len(prefix):].split('/')[0]
        require(group in N and name.rsplit('/',1)[1].startswith('I') and
                0<item.file_size<2**24 and not item.flag_bits&1 and name not in items,
                'Unexpected example entry')
        items[name]=item
        counts[group]+=1
    require(counts==N and sum(i.file_size for i in items.values())==292793356,'Incorrect example counts')
    return items


def verify(z,items):
    from hashlib import sha1
    outputs={}
    for name,entry in items.items():
        payload=z.read(entry)
        blob=sha1(b'blob '+str(len(payload)).encode('ascii')+b'\0'+payload,
                  usedforsecurity=False).hexdigest()
        outputs[name[len(ROOT):]]=[len(payload),blob]
    data=json.dumps(outputs,sort_keys=True,separators=(',',':')).encode()
    require(hashlib.sha256(data).hexdigest()==INVENTORY, 'Source object mismatch')
    terms=z.read(ROOT+'LICENSE')
    require(len(terms)<5000 and sha1(b'blob '+str(len(terms)).encode('ascii')+b'\0'+terms,
            usedforsecurity=False).hexdigest()=='e4b616ea557bb5a54b0f765ff6fc58c3ba12c68d','License changed')


@dataclass(repr=False)
class Object:
    member: str
    frames: int
    padding: tuple | None


def identify(payload):
    # A phantom UID in the upstream export can trigger a formatting warning.
    # Do not propagate any raw tag values to the result stream.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        return _identify(payload)


def _identify(payload):
    ds=pydicom.dcmread(io.BytesIO(payload),stop_before_pixels=True,specific_tags=TAGS)
    require(str(ds.SOPClassUID)==str(ds.file_meta.MediaStorageSOPClassUID) and
            ds.StudyInstanceUID and ds.SeriesInstanceUID and int(ds.get('NumberOfFrames',1))>0,
            'Unresolved series or storage class')
    pad=None
    if 'PixelPaddingValue' in ds:
        a=ds.PixelPaddingValue
        b=ds.get('PixelPaddingRangeLimit',a)
        m=float(ds.get('RescaleSlope',1.))
        d=float(ds.get('RescaleIntercept',0.))
        pad=tuple(sorted([m*float(a)+d,m*float(b)+d]))
    key=(str(ds.StudyInstanceUID),str(ds.SeriesInstanceUID))
    kind={pydicom.uid.MRImageStorage:'classic',pydicom.uid.EnhancedMRImageStorage:'enhanced',
          pydicom.uid.LegacyConvertedEnhancedMRImageStorage:'converted'}.get(ds.SOPClassUID,'other')
    return key,str(ds.get('Manufacturer','')).upper().strip(),kind,int(ds.get('NumberOfFrames',1)),pad


def groups(z,items,label):
    require(label in N, 'Unknown example set')
    groups=defaultdict(list)
    vendors=set()
    types=Counter()
    for name,item in sorted(items.items()):
        if not name.startswith(ROOT+'data/mrbias_testset_'+label+'/'):
            continue
        key,vendor,kind,n,pad=identify(z.read(item))
        if vendor:
            vendors.add(vendor)
        types[kind]+=1
        groups[key].append(Object(name,n,pad))
    require(sum(map(len,groups.values()))==N[label], 'Unaccounted input')
    stats=dict(images=N[label],storage=dict(types),studies=len({k[0] for k in groups}),
               series=len(groups),planes=sum(e.frames for v in groups.values() for e in v))
    return list(groups.values()),vendors,stats


def zip_memory(z,objects):
    result=io.BytesIO()
    with zipfile.ZipFile(result,'w',compression=zipfile.ZIP_STORED) as dest:
        for i,element in enumerate(objects):
            dest.writestr(f'input/{i:04d}.dcm',z.read(element.member))
    return result.getvalue()


def folder(root):
    where=root.resolve()/SOURCE
    require(where.is_dir() and not where.is_symlink() and where.stat().st_mode&0o077==0,
            'Use private research storage')
    path=where/'upstream.zip'
    require(not path.is_symlink() and path.is_file() and 0<path.stat().st_size<=600_000_000,
            'Use the specified release')
    return where


def method():
    base=Path(__file__).resolve().parents[1]
    current={k:digest(base/k) for k in READER}
    require(current==READER,'Use the prespecified Cortex reader')
    plan=base.parent/'docs/whole-volume/phantom-input.md'
    require(digest(plan)=='935a7ff8978a88f4dac4118fa6b055c519f8083b157437d59fdddfd4356166e6',
            'Study plan changed')
    return dict(protocol=STUDY,reader=current,release=UPSTREAM,inventory=INVENTORY,
                source_program=digest(Path(__file__)))
