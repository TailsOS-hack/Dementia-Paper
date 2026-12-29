"""Unaltered-input check and separate analysis of the WHV-X2 image edits."""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations,product
import math
from pathlib import Path
import time

import numpy as np
import torch

from cortex import inference,scan
from cortex.study import fit,freeze,native_occlusion as original
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

N = 11
VIEWS = ('top','random','low')
SCALES = (3.,1.5)


def exact(values):
    """Unstratified bootstrap law, with exact integer masses and score sums."""
    x = np.asarray(values,dtype='d')
    n = len(x)
    require(x.shape==(n,) and 0<n<=N and np.isfinite(x).all(),'Invalid paired effects')
    if n==1:
        return dict(n=1,patterns=1,draws=1,ci=[float(x[0])]*2,omit_sign=None)
    pairs = [float(v).as_integer_ratio() for v in x]
    scale = max(b for a,b in pairs)
    units = [a*(scale//b) for a,b in pairs]
    require(n*max(map(abs,units))<2**63,'Scale too fine for exact sums')
    size = math.comb(2*n-1,n-1)
    # The separators mark n bins holding a total of n repeated people.
    cuts = np.empty((size,n+1),dtype='i2')
    cuts[:,0],cuts[:,-1] = -1,2*n-1
    cuts[:,1:n] = np.fromiter(combinations(range(2*n-1),n-1),dtype=('i2',(n-1,)),count=size)
    counts = np.diff(cuts,axis=1)-1
    require(counts.min()==0 and np.all(counts.sum(1)==n),'Invalid enumeration')
    factorials = np.array([math.factorial(k) for k in range(n+1)],dtype='i8')
    labels = np.zeros(size,dtype='i8')
    divisors = np.ones(size,dtype='i8')
    for j,v in enumerate(units):
        labels += counts[:,j].astype('i8')*v
        divisors *= factorials[counts[:,j]]
    multiplicity = math.factorial(n)//divisors
    order = np.argsort(labels)
    cdf = np.cumsum(multiplicity[order],dtype='i8')
    require(cdf[-1]==n**n and multiplicity.min()==1,'Incomplete enumeration')
    def quantile(k):
        j = int(np.searchsorted(cdf,(k*n**n+39)//40))
        return int(labels[order[j]])/(n*scale)
    deleted = [sum(units)-v for v in units]
    sign = 'positive' if min(deleted)>0 else 'negative' if max(deleted)<0 else 'not uniform'
    return dict(n=n,patterns=size,draws=n**n,ci=[quantile(1),quantile(39)],omit_sign=sign)


def describe(values):
    x = [float(v) for v in values if v is not None]
    n = len(x)
    require(np.isfinite(x).all(),'Nonfinite observations')
    result = dict(n=n,missing=len(values)-n,mean=None,median=None,iqr=None,ci=None)
    if n:
        q = np.quantile(x,[.25,.5,.75])
        result.update(mean=math.fsum(x)/n,median=float(q[1]),iqr=[float(q[0]),float(q[2])])
    if n>1:
        rng = np.random.Generator(np.random.PCG64(4816))
        order = rng.integers(n,size=(10000,n))
        weights = np.array([np.count_nonzero(order==j,axis=1) for j in range(n)])
        sims = np.sum(weights*np.asarray(x)[:,None],axis=0)/n
        result['ci'] = np.quantile(sims,[.025,.975]).tolist()
    return result


def agree(stored,expected):
    require(set(stored)==set(expected),'Fields changed')
    for k,b in expected.items():
        a = stored[k]
        require(a is b if b is None or a is None else np.allclose(a,b,atol=1e-12,rtol=1e-12),
                'Summary does not agree')


def positions(selection,grid,foreground,roi):
    """Independent nearest-center check. Exact ties permit either neighbor."""
    require(roi.dtype==foreground.dtype==selection.dtype==bool and
            roi.shape==foreground.shape and foreground.ndim==selection.ndim==3 and
            foreground.any() and not np.any(roi&~foreground),'Invalid selection')
    spacing = np.diag(grid)[:3]
    require(np.allclose(grid[:3,:3],np.diag(spacing)) and spacing.min()>0. and
            np.isfinite(grid).all(),'Expected aligned 1 mm inputs')
    lower,upper = [],[]
    for j,count in enumerate(foreground.shape):
        coord = (np.arange(count)-grid[j,3])/spacing[j]
        lower.append(np.floor(coord+.5-1e-10).astype(int))
        upper.append(np.floor(coord+.5+1e-10).astype(int))
    source = np.nonzero(foreground)
    intervals = [(a[v],b[v]) for a,b,v in zip(lower,upper,source,strict=True)]
    for i,(low,high) in enumerate(intervals):
        require(low.min()>=0 and high.max()<selection.shape[i] and np.all((high-low)<=1),
                'Foreground lies outside grid')
    selected = roi[source]
    # Compare to the higher-index neighbor on a tie. Check all corners only
    # at ambiguous positions, ignoring duplicate neighbors.
    canonical = selection[tuple(h for l,h in intervals)]
    ties = np.logical_or.reduce([l!=h for l,h in intervals])
    require(np.array_equal(canonical[~ties],selected[~ties]),'Non-nearest voxel')
    count = 0
    if ties.any():
        alternatives = [(l[ties],h[ties]) for l,h in intervals]
        all_true = np.ones(ties.sum(),dtype=bool)
        any_true = np.zeros_like(all_true)
        for index in product(*alternatives):
            inside = selection[index]
            all_true &= inside
            any_true |= inside
        actual = selected[ties]
        require(not ((actual&~any_true)|(~actual&all_true)).any(),'Invalid nearest tie')
        count = int(np.count_nonzero(any_true!=all_true))
    return dict(inside=int(selected.sum()),total=len(selected),flexible=count,
                different=int(np.count_nonzero(canonical!=selected)))


def dose(raw,edit,roi,foreground,metrics,stored):
    """Absolute native intensity change per foreground voxel, scaled by contrast."""
    require(not np.any(raw[~roi]!=edit[~roi]),'Intensity outside selection changed')
    delta = np.abs(edit[roi].astype('d')-raw[roi].astype('d'))
    count = int(foreground.sum())
    white,fluid = metrics['white'],metrics['fluid']
    require(count>0 and roi.any() and np.isfinite([white,fluid]).all() and white>fluid,
            'Invalid intensity anchors')
    total = float(delta.sum()/count)
    require(abs(stored['changed_fraction']-np.count_nonzero(delta)/count)<1e-12 and
            abs(stored['native_fraction']-len(delta)/count)<1e-12 and
            0<stored['effective_fraction']<=stored['native_fraction'] and
            np.isclose(stored['mean_absolute_edit'],total,rtol=1e-6,atol=1e-12),
            'Inconsistent native dose')
    return total/(white-fluid)


def check_response(row,base,t):
    """Test direction, component sum after sigmoid and decision thresholds."""
    v = base-row['drop']
    require(0.<base<1. and 0.<=v<=1. and row['absolute']==abs(row['drop']) and
            row['flip']==int((base>=t)!=(v>=t)) and row['absolute_regional']==abs(row['regional'])
            and row['absolute_spatial']==abs(row['spatial']),'Wrong score movement')
    edited_logit = math.log(base/(1.-base))-row['regional']-row['spatial']
    estimated = .5+.5*math.tanh(.5*edited_logit)
    require(abs(estimated-v)<2.e-5,'Component changes disagree with edited score')
    return abs(estimated-v)


def unchanged(raw,labels,case,base,net):
    structures,again = scan.analyze(raw,np.eye(4))
    require(np.array_equal(structures.original_labels,labels),'Different unedited anatomy')
    require(np.array_equal(case.features,again.features) and
            np.array_equal(case.projector.grid,again.projector.grid) and case.coverage==again.coverage,
            'Different unedited tensor, grid or coverage')
    check = net.explain(again.features)
    require(base.called_ad==check.called_ad and base.probability==check.probability and
            np.array_equal(base.signed,check.signed),'Different unedited score or attribution')
    return int(labels.size)


def unedited_and_masks(root,i,r,j,old,net,seal):
    raw,labels,case,base,parts = original.reference(root,i,r,j,net,old)
    foreground = labels>0
    null = unchanged(raw,labels,case,base,net)
    plan = original.matches(case.features,base.signed,i)
    result = dict(checked_voxels=null,targets=plan is not None,views={})
    if plan is None:
        return result
    locations = {k:original.transfer(t[0],case.projector.grid,foreground) for k,t in plan.items()}
    verify = {k:positions(plan[k][0],case.projector.grid,foreground,area) for k,area in locations.items()}
    require(all(not (locations['top']&locations[k]).any() for k in VIEWS[1:]),
            'Overlapping native masks')
    for s in SCALES:
        blurred = original.foreground_blur(raw,foreground,s)
        subset = {}
        for k in VIEWS:
            path = root/'native-occlusion'/f'{i:03}-{s}-{k}.json'
            data = read(path)
            require(data['identity']==dict(source=r['cache'],i=i,sigma=s,condition=k,method=seal),
                    'Incorrect intervention')
            v = data['result']
            roi = locations[k]
            check = dict(grid=verify[k],entry=digest(path),has_result=False)
            require(v['matching']==plan[k][1],'Different matched blocks')
            if roi.any():
                image,measures = original.implant(raw,blurred,roi,foreground)
                require(hashlib.sha256(image).hexdigest()==v['pixels'] and measures==v['edit'],
                        'Altered intervention')
                check['dose'] = dose(raw,image,roi,foreground,case.metrics,v['edit'])
                fixed = original.fixed_labels(case,image,foreground)
                require(np.array_equal(case.features[1:],fixed[1:]),'Edited fixed tissue')
                require(original.response(net,base.probability,parts,fixed)==v['fixed'],
                        'Different fixed response')
                check['fixed_error'] = check_response(v['fixed'],base.probability,net.threshold)
                if 'full' in v:
                    require('error' not in v and 'labels' in v,'Partial full-path response')
                    check['full_error'] = check_response(v['full'],base.probability,net.threshold)
                    check['has_result'] = True
                else:
                    require(v['error'] and 'labels' not in v,'Undocumented failure')
            else:
                require(v['error']=='empty native projection' and 'pixels' not in v,
                        'Incorrect empty projection')
            subset[k] = check
        result['views'][str(s)] = subset
    return result


def contrasts(rows,expected,sigma):
    """Recalculate all means and resampling limits, including the failure denominators."""
    require(len(rows)==expected['n'] and sum(not r for r in rows)==expected['missing_maps'],
            'Wrong number of original observations')
    result = {}
    for other in VIEWS[1:]:
        column = expected['top_minus_'+other]
        result[other] = {}
        for metric in ['drop','absolute']:
            for path in ['fixed','full','full_minus_fixed']:
                def value(r,key):
                    v = r[key]
                    if path=='full_minus_fixed':
                        return v['full'][metric]-v['fixed'][metric]
                    return v[path][metric]
                changes = []
                for r in rows:
                    try:
                        changes.append(value(r,'top')-value(r,other))
                    except KeyError:
                        changes.append(None)
                agree(column[path+'_'+metric],describe(changes))
                if (sigma,other,metric,path)==(3.,'random','drop','full'):
                    x = [v for v in changes if v is not None]
                    result[other]['bootstrap'] = exact(x) if x else None
                    result[other]['signs'] = {k:sum(int(np.sign(v)==j) for v in x)
                                              for j,k in [(-1,'negative'),(0,'zero'),(1,'positive')]}
        def delta(r):
            if not r or 'dose' not in r['top'] or 'dose' not in r[other]:
                return None
            return r['top']['dose']-r[other]['dose']
        result[other]['dose_difference'] = describe([delta(r) for r in rows])
    result['dose'] = {k:describe([r.get(k,{}).get('dose') for r in rows]) for k in VIEWS}
    return result


def signature(root,report):
    folder = root/'native-occlusion'
    method = original.method(root)
    require(read(folder/'method.json')==report['method']==method and
            original.CONDITIONS==VIEWS and original.SIGMAS==SCALES,'Incorrect intervention study')
    return dict(name='WHV-X2V',parent=digest(folder/'summary.json'),
                protocol=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/native-verification.md'),
                code=digest(Path(__file__)),definition=digest(folder/'method.json'))


def run(root):
    torch.set_num_threads(4)
    out = root/'native-verification'
    private(out)
    folder = root/'native-occlusion'
    report = read(folder/'summary.json')
    stamp = signature(root,report)
    proof = freeze.verify_lock(root/'tensors',root/'run')
    net = inference.Ensemble.load(root/'run/frozen/E.pt',proof['arms']['E']['sha256'])
    old = read(root/'report/validation.json')
    require(proof['candidate']==old['candidate']=='E' and old['lock']==digest(root/'run/lock.json'),
            'Different research model')
    roster = [(i,r) for i,r in enumerate(fit.manifest(root/'tensors')) if r['split']=='val']
    require(len(roster)==N,'Wrong original denominator')
    groups = {str(s):[] for s in SCALES}
    hashes,entries,checks = [],{},[]
    total = maps = 0
    for j,(i,r) in enumerate(roster):
        start = time.monotonic()
        dest = out/f'{j:02}.json'
        identity = dict(row=i,person=j,study=stamp,origin=r['cache'])
        if not dest.exists():
            result = unedited_and_masks(root,i,r,j,old,net,stamp['definition'])
            write_json(dest,dict(identity=identity,details=result))
        saved = read(dest)
        require(saved['identity']==identity,'Changed verification input')
        hashes.append(digest(dest))
        case = saved['details']
        total += case['checked_voxels']
        maps += int(case['targets'])
        for s in SCALES:
            visit = {}
            if case['targets']:
                for k in VIEWS:
                    v = case['views'][str(s)][k]
                    path = folder/f'{i:03}-{s}-{k}.json'
                    require(digest(path)==v['entry'],'Changed intervention record')
                    entries[path.name] = v['entry']
                    visit[k] = read(path)['result']
                    if 'dose' in v:
                        visit[k]['dose'] = v['dose']
                    checks.append(v)
            groups[str(s)].append(visit)
        print(f'Unedited and paired verification · {j+1}/{N} · {time.monotonic()-start:.1f} s',flush=True)
    require(len(entries)==maps*6 and len(entries)==len(list(folder.glob('*-*-*.json'))),
            'Wrong intervention inventory')
    report2 = {str(s):contrasts(groups[str(s)],report['summary'][str(s)],s) for s in SCALES}
    for key,rows in groups.items():
        require(original.summary(rows)==report['summary'][key],'Changed original summary')
    summary = dict(unchanged=N,checked_voxels=total,targets=maps,edits=len(checks),
                   available=sum(v['has_result'] for v in checks),
                   errors={k:max((v[k] for v in checks if k in v),default=None)
                           for k in ('full_error','fixed_error')},
                   grid={k:sum(v['grid'][k] for v in checks)//2 for k in
                         ('total','inside','flexible','different')},paired=report2)
    require(stamp==signature(root,read(folder/'summary.json')) and
            proof==freeze.verify_lock(root/'tensors',root/'run') and
            all(digest(folder/name)==h for name,h in entries.items()) and
            hashes==[digest(out/f'{i:02}.json') for i in range(N)],'Verification inputs changed')
    final = dict(method=stamp,records=hashes,interventions=entries,summary=summary)
    if (out/'summary.json').exists():
        require(read(out/'summary.json')==final,'Conflicting verification')
    else:
        write_json(out/'summary.json',final)
    print('Verified original MRI, interventions and participant-level uncertainty.',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
