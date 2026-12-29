"""WHV-L8. Check recorded face counts, minimum cuts and the summary a second way."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import math
from pathlib import Path
from statistics import fmean

from cortex.study import boundary_study as main
from cortex.study import center_capture as capture
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

DIRECTIONS = ('inferior','superior','posterior','anterior','left','right')
DEPTHS = (1,10,50)
GROUPS = ('all','Besga','COB','CLB')


def equal(a,b):
    require(math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10),
            'Inconsistent boundary amount')


def distribution(items,entry):
    ordered = sorted(items)
    n = len(ordered)
    require(n>0 and entry['n']==n,'Missing observations')
    equal(entry['min'],ordered[0])
    equal(entry['max'],ordered[-1])
    equal(entry['mean'],fmean(ordered))
    for q,k in ((1,'p05'),(10,'median'),(19,'p95')):
        position = Fraction((n-1)*q,20)
        i,j = math.floor(position),math.ceil(position)
        equal(entry[k],ordered[i]+(ordered[j]-ordered[i])*float(position-i))


def tissue(d):
    histogram = {int(k):n for k,n in d['histogram'].items()}
    require(all(isinstance(v,int) and v>0 for v in histogram.values()), 'Invalid histogram values')
    def value(*labels):
        return sum(histogram.get(x,0) for x in labels)
    n = sum(histogram.values())
    require(d['voxels']==n,'Changed boundary area')
    # Count by anatomical grouping first, then check each individual regional pair.
    numbers = {'brainstem':value(16),'cerebellum':value(7,8,46,47),
               'cerebral':value(2,3,41,42),'fluid':value(4,5,14,15,24,43,44)}
    numbers['other'] = n-sum(numbers.values())
    require(d['tissue']==numbers, 'Tissue composition changed')
    order = sorted(numbers,key=numbers.get,reverse=True)
    dominant = 'none' if not n else 'tie' if numbers[order[0]]==numbers[order[1]] else order[0]
    require(d['dominant']==dominant,'Incorrect plurality')
    measured = {'cortex':3,'white':2,'lateral':4,'hippocampus':17,'inferior horn':5,
                'amygdala':18,'CSF':24,'thalamus':10}
    targets = {k:value(v,v+39) if v!=24 else value(24) for k,v in measured.items()}
    require(targets==d['regions'] and sum(targets.values())<=n, 'Different regional definitions')
    return n


def surface(d,geometry,limit):
    n = tissue(d)
    require(0<=n<=limit and geometry['spacing']>0, 'Face area outside array')
    a = geometry['voxel']
    b = geometry['spacing']
    area = n*a/b
    equal(area,d['mm2'])
    equal(n*geometry['product'],d['product'])
    equal(n*geometry['cross'],d['cross'])
    equal(d['product'],area)
    require(d['flagged'] is (area>=180.) and 0<=d['cross']<=d['product']+1.e-7, 'Warning differs')


def record(value):
    orig = value['faces']
    shape = value['shape']
    n = value['total']
    require(len(shape)==3 and min(shape)>1 and 0<n<=math.prod(shape) and
            set(orig)==set(DIRECTIONS), 'Missing original face')
    hit = []
    for axis in range(3):
        a,b = [orig[k] for k in DIRECTIONS[2*axis:2*axis+2]]
        require(a['axis']==b['axis'] and a['side']==-b['side'] and a['geometry']==b['geometry'],
                'Axes not paired')
    require({(v['axis'],v['side']) for v in orig.values()}==
            {(i,j) for i in range(3) for j in (-1,1)}, 'Duplicate face')
    peak = max(z['original']['mm2'] for z in orig.values())
    equal(peak,value['peak'])
    top = [k for k,x in orig.items() if math.isclose(peak,x['original']['mm2'],rel_tol=1e-12,abs_tol=1e-10)]
    require(value['direction']==(top[0] if len(top)==1 else 'tie') and
            value['dominant']==(orig[top[0]]['original']['dominant'] if len(top)==1 else 'tie'),
            'Different maximum face')
    for k,v in orig.items():
        grid = v['geometry']
        width = shape[v['axis']]
        plane = math.prod(shape)//width
        surface(v['original'],grid,plane)
        if v['original']['flagged']:
            hit.append(k)
        cuts = v['crops']
        require(len(cuts)==(3 if value['eligible'] else 0), 'Incorrect challenge eligibility')
        previous = 0
        for i,c in enumerate(cuts):
            s,d = c['lost'],c['depth']
            require(c['permille']==DEPTHS[i] and previous<=d<width and d>0 and
                    0<=c['preceding_loss']<s<n and 0<s-c['preceding_loss']<=plane and
                    c['preceding_loss']<Fraction(n*DEPTHS[i],1000)<=s and
                    0<c['remaining']==n-s<=(width-d)*plane, 'Unexpected or nonminimal loss')
            equal(c['fraction'],float(Fraction(s,n)))
            equal(d*grid['spacing'],c['depth_mm'])
            surface(c['face'],grid,plane)
            require(c['face']['voxels']<=c['remaining'], 'Impossible remaining anatomy')
            previous = d
    require(sorted(hit)==value['flagged'] and value['eligible'] is (len(hit)==0),
            'Eligibility differs from original warning')
    return 6+sum(len(v['crops']) for v in orig.values())

def challenge(fields,d):
    accepted = [r for r in fields if r['eligible']]
    require(d['accepted']==len(accepted) and d['examined']==len(fields) and
            d['failed']==len(fields)-len(accepted) and d['number_of_faces']==6*len(fields),
            'Original field total')
    unsupported = [r for r in fields if not r['eligible']]
    for tag,source in (('maximum_region','dominant'),('maximum_direction','direction')):
        require(d[tag]==Counter(r[source] for r in unsupported), 'Dominant category')
    tally = Counter(k for r in unsupported for k in r['flagged'])
    require(d['flagged_faces']==tally and d['original_flags']==sum(tally.values()),'Warning categories')
    faces = [f['original'] for r in fields for f in r['faces'].values()]
    for name,flag in (('product','product_flips'),('cross','cross_flips')):
        require(d[flag]==sum(int(f[name]>=180)!=int(f['flagged']) for f in faces),'Alternate area screen')
        equal(d['max_'+name+'_difference'],max(abs(f['mm2']-f[name]) for f in faces))
    equal(d['maximum_angle'],max(f['geometry']['angle'] for r in fields for f in r['faces'].values()))
    v = [f for f in faces if f['flagged']]
    require(d['eight_region_voxels']==sum(sum(f['regions'].values()) for f in v) and
            d['all_flagged_voxels']==sum(f['voxels'] for f in v), 'Regional totals')
    if v:
        distribution([sum(f['regions'].values())/f['voxels'] for f in v],d['eight_region_fraction'])
        distribution([r['peak'] for r in unsupported],d['peak_mm2'])
    else:
        require(d['eight_region_fraction'] is d['peak_mm2'] is None, 'Unobserved margin')
    require(len(d['challenges'])==(3 if accepted else 0),'Missing challenge')
    for i,s in enumerate(d['challenges']):
        require(s['permille']==DEPTHS[i] and s['people']==len(accepted) and
                s['crops']==6*len(accepted) and set(s['axes'])==set(DIRECTIONS),'Crop denominator')
        sums = [0]*len(accepted)
        for k,a in s['axes'].items():
            cuts = [v['faces'][k]['crops'][i] for v in accepted]
            marks = [int(u['face']['mm2']>=180) for u in cuts]
            require(a['warnings']==sum(marks),'Directional warning count')
            distribution([c['lost']/(c['lost']+c['remaining']) for c in cuts],a['actual_loss'])
            distribution([c['depth_mm'] for c in cuts],a['depth_mm'])
            sums = [n+m for n,m in zip(sums,marks,strict=True)]
        equal(s['fraction'],sum(sums)/s['crops'])
        require(s['warnings']==sum(sums) and s['warning_counts']==[sums.count(k) for k in range(7)],
                'Person-level counts changed')


def check(rows,fields,groups):
    require(set(groups)==set(GROUPS) and set(fields)==
            {r['i'] for r in rows if r['accepted'] or r.get('failure')==main.REASON},
            'Unexpected study records')
    count = sum(record(obs) for obs in fields.values())
    for j,r in enumerate(rows):
        require(r['i']==j and r['origin']['center'] in GROUPS[1:] and r['origin']['y'] in (0,1) and
                (j not in fields or fields[j]['eligible']==r['accepted']), 'Record status changed')
    for g in GROUPS:
        subset = [r for r in rows if g=='all' or g==r['origin']['center']]
        flow = groups[g]['flow']
        require(set(flow)=={'AD','CN'}, 'Missing class count')
        for k,entry in flow.items():
            c = [r for r in subset if r['origin']['y']==int(k=='AD')]
            good = sum(r['accepted'] for r in c)
            intake = sum(r.get('stage')=='intake' for r in c)
            margin = sum(r.get('failure')==main.REASON for r in c)
            expected = dict(n=len(c),eligible=len(c)-intake,accepted=good,intake=intake,
                            margin=margin,other=len(c)-good-intake-margin,attainable=good/len(c),
                            after_intake=good/(len(c)-intake) if intake<len(c) else None)
            require(entry==expected, 'Incorrect intake ceiling')
        sample = [fields[r['i']] for r in subset if r['i'] in fields]
        if sample:
            challenge(sample,groups[g]['measures'])
        else:
            require(groups[g]['measures'] is None, 'Absent field statistics')
    return dict(records=len(rows),fields=len(fields),original_faces=6*len(fields),
                controlled_cuts=count-6*len(fields),directions=6,loss_levels=3)


def run(root):
    rows,_ = main.source(root)
    data = main.verified(root,rows)
    folder = root/main.FOLDER
    source = folder/'summary.json'
    require(not source.is_symlink(), 'Invalid summary location')
    record0 = read(source)
    require(record0['files']=={k:digest(folder/(k+'.json')) for k in ('method','margin','accepted')},
            'Changed method or manifest')
    confirmation = check(rows,data,record0['groups'])
    receipt = dict(**confirmation,checker=digest(Path(__file__)),source=digest(source))
    capture.store(folder/'recheck.json',receipt)
    print('Verified boundary study',confirmation)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
