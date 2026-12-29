"""WHV-L8. Measure existing scan-margin flags and controlled loss on fixed labels.

Internal arrays follow the Cortex SAR convention. This module does not import a
classifier, estimate a new threshold or reinterpret the clinical meaning of a mask.
"""
from __future__ import annotations

from collections import Counter
import math
import numpy as np
from nibabel.orientations import io_orientation

from cortex import anatomy, geometry
from cortex.study.prepare import require

THRESHOLD = 180.
DIRECTIONS = ('inferior','superior','posterior','anterior','left','right')
LOSSES = (1,10,50)  # parts per thousand
TISSUE = {
    'brainstem': (16,),
    'cerebellum': (7,8,46,47),
    'cerebral': (2,3,41,42),
    'fluid': (4,5,14,15,24,43,44),
    'other': (10,11,12,13,17,18,26,28,49,50,51,52,53,54,58,60)
}


def orientation(frame):
    size = geometry.verify(frame)
    direction = io_orientation(frame)
    require(sorted(direction[:,0])==[0,1,2] and set(direction[:,1])<={-1,1},
            'Incomplete orientation')
    for axis,(code,sign) in enumerate(direction.astype(int)):
        columns = [frame[:3,i] for i in range(3) if i!=axis]
        product = math.prod(float(size[i]) for i in range(3) if i!=axis)
        cross = float(np.linalg.norm(np.cross(*columns)))
        cosine = float(sign*frame[code,axis]/size[axis])
        require(0<cosine<=1+1e-9 and 0<cross<=product+1e-9, 'Incorrect orientation')
        angle = math.degrees(math.acos(min(1.,cosine)))
        for side in (-1,1):
            key = DIRECTIONS[2*code+int(side*sign>0)]
            yield axis,side,key,dict(spacing=float(size[axis]),voxel=float(size.prod()),
                                     product=product,cross=cross,angle=angle)


def faces(image,area):
    """Check counts via both a histogram and an enumeration of unique labels."""
    values,freq = np.unique(image,return_counts=True)
    require(set(map(int,values))<=set(anatomy.LABELS), 'Unexpected tissue type')
    hist = np.bincount(image.ravel(),minlength=61)
    require(np.array_equal(freq,hist[values]) and int(hist.sum())==image.size, 'Unstable face counts')
    groups = {t:int(hist[list(ids)].sum()) for t,ids in TISSUE.items()}
    n = sum(groups.values())
    require(n==np.count_nonzero(image)==image.size-int(hist[0]), 'Face accounting')
    regions = {k:int(hist[list(ids)].sum()) for k,ids in zip(
        geometry.CHANNELS[2:],geometry.REGIONS,strict=True)}
    peak = [k for k,v in groups.items() if v==max(groups.values())]
    name = 'none' if n==0 else 'tie' if len(peak)>1 else peak[0]
    # Preserve the exact order of operations in geometry.qc at 180 mm².
    original = n*area['voxel']/area['spacing']
    prod = n*area['product']
    corrected = n*area['cross']
    return dict(voxels=n,mm2=original,product=prod,cross=corrected,
                flagged=bool(original>=THRESHOLD),dominant=name,tissue=groups,regions=regions,
                histogram={str(k):int(v) for k,v in zip(values,freq,strict=True) if k})


def cropping(image,counts,total,area,loss):
    """Start at one exterior face. The row at index d is the first retained plane."""
    require(loss in LOSSES and len(counts)==len(image) and total==int(counts.sum())>0,
            'Invalid crop')
    target = (int(total)*loss+999)//1000
    cum = np.cumsum(counts,dtype=np.int64)
    depth = int(np.searchsorted(cum,target))+1
    require(0<depth<len(counts), 'No retained planes')
    n = int(cum[depth-1])
    before = int(cum[depth-2]) if depth>1 else 0
    require(before*1000<total*loss<=n*1000 and n<total and
            np.count_nonzero(image[:depth])==n and int(counts[depth:].sum())+n==total,
            'Loss or minimum depth check failed')
    face = faces(image[depth],area)
    require(face['voxels']==int(counts[depth]), 'Wrong crop boundary')
    return dict(permille=loss,depth=depth,depth_mm=depth*area['spacing'],lost=n,remaining=total-n,
                preceding_loss=before,
                fraction=n/total,face=face)


def measure(labels,frame,eligible):
    require(type(eligible) is bool and labels.dtype==np.uint8 and labels.ndim==3 and min(labels.shape)>1,
            'Invalid source field')
    ids = [k for group in TISSUE.values() for k in group]
    require(len(ids)==len(set(ids)) and set(ids)==set(anatomy.LABELS)-{0}, 'Unassigned tissue')
    hist = np.bincount(labels.ravel(),minlength=61)
    require(set(np.flatnonzero(hist))<=set(anatomy.LABELS), 'Unknown label')
    total = int(hist[1:].sum())
    require(total>0, 'No tissue field')
    records = {}
    for axis,side,key,area in orientation(frame):
        image = np.moveaxis(labels,axis,0)
        if side>0:
            image = image[::-1]
        counts = np.count_nonzero(image,axis=(1,2))
        first = faces(image[0],area)
        require(first['voxels']==int(counts[0]) and total==int(counts.sum()),
                'Inconsistent face size')
        crops = [cropping(image,counts,total,area,t) for t in LOSSES] if eligible else []
        depths = [v['depth'] for v in crops]
        require(depths==sorted(depths), 'Nonmonotonic removal')
        records[key] = dict(axis=axis,side=side,geometry=area,original=first,crops=crops)
    require(set(records)==set(DIRECTIONS), 'Missing boundary')
    triggered = sorted(k for k,v in records.items() if v['original']['flagged'])
    require(bool(triggered)!=eligible, 'Original safety rule disagrees')
    peak = max(v['original']['mm2'] for v in records.values())
    choices = [k for k,v in records.items() if math.isclose(v['original']['mm2'],peak,
                                                            rel_tol=1e-12,abs_tol=1e-10)]
    location = choices[0] if len(choices)==1 else 'tie'
    tissue = records[location]['original']['dominant'] if len(choices)==1 else 'tie'
    return dict(total=total,shape=list(labels.shape),faces=records,flagged=triggered,peak=peak,direction=location,
                dominant=tissue,eligible=eligible)

def distribution(v):
    v = np.asarray(v,'d')
    require(v.size>0 and v.ndim==1 and np.isfinite(v).all(), 'No finite observations')
    q = np.quantile(v,[.05,.5,.95])
    return dict(n=len(v),mean=float(v.mean()),min=float(v.min()),p05=float(q[0]),
                median=float(q[1]),p95=float(q[2]),max=float(v.max()))


def challenge(accepted):
    require(accepted and all(r['eligible'] for r in accepted), 'Need eligible masks')
    results = []
    for j,loss in enumerate(LOSSES):
        counts = []
        by_direction = {}
        for record in accepted:
            vectors = [record['faces'][k]['crops'][j] for k in DIRECTIONS]
            require(all(v['permille']==loss for v in vectors),'Loss challenge changed')
            counts.append(sum(int(v['face']['flagged']) for v in vectors))
        for key in DIRECTIONS:
            obs = [r['faces'][key]['crops'][j] for r in accepted]
            by_direction[key] = dict(warnings=sum(int(t['face']['flagged']) for t in obs),
                                     actual_loss=distribution([v['fraction'] for v in obs]),
                                     depth_mm=distribution([v['depth_mm'] for v in obs]))
        total = sum(counts)
        require(total==sum(t['warnings'] for t in by_direction.values()),'Changed crop count')
        results.append(dict(permille=loss,people=len(counts),warnings=total,crops=6*len(counts),
                            fraction=math.fsum(k/6 for k in counts)/len(counts),
                            warning_counts=[counts.count(i) for i in range(7)],axes=by_direction))
    return results

def summarize(fields):
    """Count each original field once. Challenges are averaged within field."""
    if not fields:
        return None
    faces0 = [x['original'] for s in fields for x in s['faces'].values()]
    present = [r for r in fields if r['eligible']]
    failed = [r for r in fields if not r['eligible']]
    require(len(faces0)==6*len(fields),'Expected six source faces per record')
    obs = [f for f in faces0 if f['flagged']]
    region = [sum(f['regions'].values())/f['voxels'] for f in obs]
    numerator = sum(sum(f['regions'].values()) for f in obs)
    total = sum(f['voxels'] for f in obs)
    return dict(examined=len(fields),accepted=len(present),failed=len(failed),
                original_flags=len(obs),number_of_faces=6*len(fields),
                maximum_region=dict(Counter(r['dominant'] for r in failed)),
                maximum_direction=dict(Counter(r['direction'] for r in failed)),
                flagged_faces=dict(Counter(key for r in failed for key in r['flagged'])),
                eight_region_fraction=distribution(region) if region else None,
                eight_region_voxels=numerator,all_flagged_voxels=total,
                peak_mm2=distribution([r['peak'] for r in failed]) if failed else None,
                maximum_angle=max(v['geometry']['angle'] for r in fields for v in r['faces'].values()),
                max_product_difference=max(abs(x['mm2']-x['product']) for x in faces0),
                max_cross_difference=max(abs(x['mm2']-x['cross']) for x in faces0),
                product_flips=sum((x['product']>=THRESHOLD)!=x['flagged'] for x in faces0),
                cross_flips=sum((x['cross']>=THRESHOLD)!=x['flagged'] for x in faces0),
                challenges=challenge(present) if present else [])
