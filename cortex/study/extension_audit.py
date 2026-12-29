"""L3, L5 and T2. Reconstruct group exclusions, calibration and paired intervals.

Use the retained out-of-group outputs. No features, weights or cutoffs are selected here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import math
import os
from pathlib import Path
from statistics import median

import numpy as np

from cortex.study import (center_audit as audit, center_capture, center_lock, center_train,
                          grid_report, local_report, transformer_report)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


STUDIES = {
    'L3': ('local-training','clinical',local_report.version,local_report.job.check),
    'L5': ('grid-training','clinical',grid_report.version,grid_report.job.check),
    'T2': ('transformer-training','summary',transformer_report.signature,transformer_report.fit.confirmed)
}
METHODS = {'L3':('Grid','Shape','Signal','Pair'), 'L5':('Volume','Form','Guard'),
           'T2':('First','Mean','Random','Terms','Joint','Stable')}
BASELINES = {'L3':('V','E','R','J'),'L5':('J','V'),'T2':('V','E','R','J')}
SHAPE = ('Form-Volume','Guard-Form','Guard-Volume')
PAIRS = {
    'L3':('Pair-J','Pair-V','Pair-Signal','Signal-Shape','Shape-Grid','Grid-J','Pair-R','Pair-E'),
    'L5':(*SHAPE,'Form-J','Guard-V','Form_display-Volume_display','Guard_display-Form_display',
          'Guard_display-Volume_display','Volume_display-Volume','Form_display-Form','Guard_display-Guard'),
    'T2':('Stable-V','Stable-Joint','Stable-Terms','Mean-First','Mean-Random','Joint-Terms',
          'Stable-E','Stable-R','Terms-J','First-Random')
}
CENTERS = audit.GROUPS


def validate_rules(rows,locked,included,name):
    """Independently reconstruct which centers supply each single-output calibration."""
    raw = locked['raw']
    recipes = locked['calibrations']
    arms = METHODS[name]
    require(len(rows)==len(raw)==len(included)>0 and set(recipes)=={'3','5','6','7'} and
            set(locked['models'])==set('1234567'), 'Invalid prediction archive')
    bits = [audit.BITS[r['origin']['center']] for r in rows]
    for i,(row,pred,ok,b) in enumerate(zip(rows,raw,included,bits,strict=True)):
        require(i==row['i'] and (row['accepted'] or not ok) and
                set(pred)=={str(m) for m in range(1,7) if not b&m}, 'Wrong out-of-group source')
        for d in pred.values():
            require(set(d)==(set(arms) if ok else set()) and
                    all(len(q)==(2 if name=='L5' else 1) and all(map(math.isfinite,q))
                        for q in d.values()), 'Missing or invalid score')
    for key,t in locked['models'].items():
        expected = [i for i,b in enumerate(bits) if int(key)&b and included[i]]
        if name=='T2':
            require(set(t)==set(arms), 'Unexpected transformer fits')
            listings = t.values()
        else:
            require(set(t['models'])==set(arms), 'Unexpected regional fits')
            listings = [t]
        for fit in listings:
            require(fit['indices']==expected and fit['mask']==int(key), 'Wrong training set')
    gaps = []
    for key,rules in recipes.items():
        m = int(key)
        source = [[i,m-b] for i,b in enumerate(bits) if m&b]
        require(rules['mask']==m and rules['source']==source and set(rules['models'])==set(arms),
                'Calibration uses wrong group')
        y = [rows[i]['origin']['y'] for i,_ in source]
        for arm,t in rules['models'].items():
            # The grid study also applies the native rules to a second representation.
            v = [raw[i][str(j)].get(arm) for i,j in source]
            zp = [audit.scores([r[0]] if r is not None else None,t) for r in v]
            present = [(z,label) for (z,_),label in zip(zp,y,strict=True) if math.isfinite(z)]
            require((len(y),sum(y),len(present),sum(label for _,label in present))==
                    (t['n'],t['ad'],t['available'],t['positive_available']),
                    'Incorrect calibration denominator')
            cuts = audit.operating(y,[p for _,p in zp])
            require(cuts==(t['threshold'],t['balanced']), 'Cutoff differs')
            if t['slope'] is not None:
                z,target = zip(*present,strict=True)
                gaps.append(audit.certificate(z,target,t['slope'],t['offset']))
                require(t['failure']==(None if cuts[0] is not None else 'infeasible threshold'),
                        'Incorrect calibration outcome')
            else:
                require(t['offset'] is None and t['failure'] in
                        ('insufficient variation or classes','calibration failed'), 'Absent calibration')
    return dict(fits=7*len(arms),calibration_sets=4*len(arms),verified=len(gaps),
                maximum_gap=max(gaps,default=None))


def sample(rows,name,locked,prior,original,center):
    ids = [i for i,r in enumerate(rows) if r['origin']['center']==center]
    mask = str(7-audit.BITS[center])
    arms = {}
    for k in (*METHODS[name],*BASELINES[name]):
        baseline = k in BASELINES[name]
        spec = (prior if baseline else locked)['calibrations'][mask]['models'][k]
        raw = original if baseline else locked['raw']
        vectors = [raw[i][mask].get(k) for i in ids]
        for j in range(2 if name=='L5' and not baseline else 1):
            pairs = [audit.scores(v if baseline or v is None else [v[j]],spec) for v in vectors]
            z,p = np.array(pairs).T
            arms[k+('_display' if j else '')] = (z,p,spec)
    y = np.array([rows[i]['origin']['y'] for i in ids])
    age = np.array([rows[i]['origin']['age'] for i in ids],float)
    return y,age,arms


def selected(data,key):
    y,age,arms = data
    if key=='results':
        return np.ones(len(y),bool)
    if key in ('ages60to85','age'):
        return (age>=60)&(age<=85)
    require(key in ('common','calibrated'), 'Invalid restriction')
    i = int(key=='calibrated')
    return np.isfinite([d[i] for d in arms.values()]).all(axis=0)


def intervals(data,table,pairs):
    require(set(data)==set(table['models']) and set(table['contrasts'])==set(pairs),
            'Models or comparisons changed')
    n = 0
    for k in (*data,*pairs):
        if k in data:
            values = data[k]
            entry = table['models'][k]
        else:
            left,right = k.split('-')
            values = {s:v-data[right][s] for s,v in data[left].items()}
            entry = table['contrasts'][k]
        require(set(entry)==set(values), 'Metrics changed')
        for label,value in values.items():
            audit.summary(value,entry[label])
            n += 1
    return n


def grid_changes(x,z,w,details):
    a,b = x[1],z[1]
    valid = np.isfinite(a)
    cutoff = x[2]['threshold']
    require(np.array_equal(valid,np.isfinite(b)) and x[2]==z[2], 'Different cutoffs or coverage')
    delta = b[valid]-a[valid]
    weight = w[valid]
    denom = weight.sum(axis=0)
    pos = neg = None
    flips = np.full(w.shape[1],np.nan)
    decisions = 0
    if cutoff is not None:
        diff = (b[valid]>=cutoff).astype(int)-(a[valid]>=cutoff).astype(int)
        pos,neg = int((diff>0).sum()),int((diff<0).sum())
        decisions = len(diff)
        flips = audit.quotient(weight[diff!=0].sum(0),denom)
    require((len(a),len(delta),pos,neg,decisions)==tuple(details[k] for k in
            ('n','paired','higher','lower','decisions')), 'Grid pair counts changed')
    audit.equal(max(abs(delta),default=None),details['largest'])
    return dict(shift=audit.quotient((weight*delta[:,None]).sum(0),denom),
                absolute=audit.quotient((weight*abs(delta)[:,None]).sum(0),denom),
                coverage=denom/len(a),flips=flips)


def reconstruct(groups,table,selection,pairs,reps,drift=None):
    masks = {g:selected(d,selection) for g,d in groups.items()}
    if any(set(groups[g][0][masks[g]])!={0,1} for g in groups):
        require(table is None, 'Unsupported restricted analysis')
        return None
    require(table is not None and set(table)=={*CENTERS,'overall','brainlat'},
            'Missing group results')
    estimates = {}
    movements = {}
    n = traces = total = 0
    for j,g in enumerate(CENTERS):
        y,age,arms = groups[g]
        take = masks[g]
        labels = y[take]
        total += len(labels)
        block = table[g]
        require((len(labels),int(labels.sum()),int((1-labels).sum()))==
                (block['people'],block['ad'],block['cn']) and set(arms)==set(block['detail']),
                'Denominator or model mismatch')
        w = audit.weights(labels,85791+j,reps)
        estimates[g] = {k:audit.metrics(labels,age[take],w,z[take],p[take],spec,block['detail'][k])
                        for k,(z,p,spec) in arms.items()}
        n += intervals(estimates[g],block,pairs)
        if drift is not None:
            require(selection=='results' and take.all(), 'Restricted grid changes')
            movements[g] = {k:grid_changes(arms[k],arms[k+'_display'],w,drift[g]['detail'][k])
                            for k in METHODS['L5']}
            traces += intervals(movements[g],drift[g],SHAPE)
    for label,subset in [('overall',CENTERS),('brainlat',CENTERS[1:])]:
        def pooled(data):
            return {k:{field:sum(data[g][k][field] for g in subset)/len(subset)
                       for field in entry} for k,entry in data[subset[0]].items()}
        n += intervals(pooled(estimates),table[label],pairs)
        if drift is not None:
            traces += intervals(pooled(movements),drift[label],SHAPE)
    return dict(n=total,estimates=n,drift=traces)


def local_maps(rows,items,scores,report):
    """Check coverage and additive terms against the omitted Pair logits."""
    require(set(report)=={'all',*CENTERS}, 'Missing explanation group')
    for i,(r,m,outputs) in enumerate(zip(rows,items,scores,strict=True)):
        group = r['origin']['center']
        require((m['i'],m['center'],m['valid'])==(i,group,r['accepted']), 'Map row changed')
        if m['valid']:
            logit = outputs[str(7-audit.BITS[group])]['Pair'][0]
            audit.equal(logit,m['raw'],1.e-9)
            terms = m['terms']
            require(len(terms)==61 and len(m['blocks'])==3, 'Incorrect feature count')
            for block,part in zip(m['blocks'],(terms[:5],terms[5:37],terms[37:]),strict=True):
                audit.equal(block,math.fsum(part),1.e-9)
            audit.equal(math.fsum(m['blocks'])+m['intercept'],m['raw'],1.e-8)
            require(0<=m['error']<1.e-8 and
                    (m['dice'] is not None)==(m['local'] and m['diffuse']) and
                    math.isfinite(m['difference']) and m['difference']>=0, 'Invalid map support')
    for g,stats in report.items():
        people = [r for r in items if g in ('all',r['center'])]
        ok = [r for r in people if r['valid']]
        require(len(people)==stats['planned'] and len(ok)==stats['scored'] and
                max(r['error'] for r in ok)==stats['max_error'] and
                all(sum(r['zero'][j] for r in ok)==stats['zero'][j] for j in range(2))
                and all(sum(r[k] for r in ok)==stats[k] for k in ('local','diffuse')),
                'Incorrect map comparison count')
        for key in ('rank','dice','difference'):
            values = [r[key] for r in ok if r[key] is not None]
            obs = stats[key]
            require(len(values)==obs['n'], 'Missing paired map')
            audit.equal(obs['mean'],math.fsum(values)/len(values) if values else None)
            audit.equal(obs['median'],median(values) if values else None)
        for j in range(3):
            x = [r['blocks'][j] for r in ok]
            audit.equal(math.fsum(x)/len(ok),stats['signed'][j])
            audit.equal(math.fsum(map(abs,x))/len(ok),stats['absolute'][j])
    return len(items)


def transformer_fields(rows,fields,report):
    require(set(report)=={'pooled',*CENTERS}, 'Missing geometry group')
    for i,(r,f) in enumerate(zip(rows,fields,strict=True)):
        require(f['i']==r['i']==i and (not f['accepted'] or r['accepted']),
                'Transformer record identity')
        if not f['accepted']:
            continue
        p = f['properties']
        require(p['axes']==r['brain_axes'] and 1<=p['expansion']<=1.5 and 0<=p['angle']<=45 and
                0<=p['rms']<=15 and p['margin']>=2.-1.e-6 and 0<=p['error']<1.e-10 and
                0<p['local']<=p['patches']<=216, 'Technical values outside planned range')
    for name,result in report.items():
        ids = [i for i,r in enumerate(rows) if name in ('pooled',r['origin']['center'])]
        records = [fields[i] for i in ids]
        failed = Counter(r['stage']+'_'+r['failure'] for r in records if not r['accepted'])
        good = [r['properties'] for r in records if r['accepted']]
        planes = [sum(r['axes'][j] for r in good) for j in range(3)]
        require((len(records),len(good),dict(failed),sum(p['expansion']>1 for p in good),planes)==
                tuple(result[k] for k in ('n','included','failures','expanded','planes')),
                'Incorrect geometric coverage')
        for k in ('rms','angle','patches','margin','expansion','local','error'):
            ordered = sorted(r[k] for r in good)
            for p,b in zip((0,250,500,750,1000),result['percentiles'][k],strict=True):
                audit.equal(audit.quantile(ordered,p),b)
    return len(fields)



def conclusions(doc,name):
    """Verify decision criteria without promoting a substitute endpoint."""
    results = doc['results']
    paired = results['overall']['contrasts']
    tables = [results[g]['detail'] for g in CENTERS]
    def win(key):
        z = paired[key]['balanced_accuracy']
        return z['valid']==z['total'] and z['ci'] is not None and min(z['ci'])>0
    def coverage(arm,refs):
        return all(t[arm][f]>=t[ref][f] for t in tables for ref in refs
                   for f in ('raw_scored','calibrated'))
    def varied(arms):
        return all(t[k]['threshold'] is not None and min(t[k]['threshold'][f]
                   for f in ('positive','negative'))>0 for k in arms for t in tables)
    def targets(arm):
        for block in tables:
            d = block[arm]['threshold']
            if d is None:
                return False
            for metric in ('sensitivity','specificity'):
                if d[metric]<.85 or d[metric+'_ci'][0]<.80:
                    return False
        return True
    def nonnegative(key,metric):
        value = paired[key][metric]['estimate']
        return value is not None and value>=0
    if name=='T2':
        v,t = win('Stable-V'),win('Stable-Terms')
        keep,multiple = coverage('Stable',['V']),varied(['Stable'])
        correct = dict(improves_V=v,improves_Terms=t,coverage=keep,no_collapse=multiple,
                       priority=all((v,t,keep,multiple)),clinical_targets=targets('Stable'))
    elif name=='L3':
        correct = dict(above_J=win('Pair-J'),above_V=win('Pair-V'),coverage=coverage('Pair',['J','V']),
                       varied=varied(['Pair']),class_goals=targets('Pair'))
    else:
        z = doc['drift']['brainlat']['contrasts']['Guard-Form']['absolute']
        smaller = z['valid']==z['total'] and z['ci'] is not None and max(z['ci'])<0
        shape = dict(increase=win('Form-Volume'),ranking=nonnegative('Form-Volume','auroc'),
                     coverage=coverage('Form',['J','V']),varied=varied(['Form','Form_display']))
        guard = dict(smaller=smaller,accuracy=nonnegative('Guard-Form','balanced_accuracy'),
                     coverage=coverage('Guard',['J','V']),varied=varied(['Guard','Guard_display']))
        correct = dict(shape=shape,stability=guard,shape_priority=all(shape.values()),
                       stability_priority=all(guard.values()))
    require(doc['criteria']==dict(correct,external_validation=False),
            'Model advancement or validation status does not follow the fixed rules')


def audit_result(rows,name,locked,prior,original,included,doc,reps=10_000):
    fits = validate_rules(rows,locked,included,name)
    inputs = {c:sample(rows,name,locked,prior,original,c) for c in CENTERS}
    extra = {'L3':('ages60to85',),'L5':('common',),'T2':('age','common','calibrated')}
    tables = {}
    for key in ('results',*extra[name]):
        grid = doc['drift'] if name=='L5' and key=='results' else None
        tables[key] = reconstruct(inputs,doc[key],key,PAIRS[name],reps,grid)
    totals = sum(r['estimates']+r['drift'] for r in tables.values() if r)
    conclusions(doc,name)
    return dict(calibration=fits,records=len(rows),included=sum(map(int,included)),
                resamples=reps,tables=tables,verified=totals)


def run(root,name):
    folder,file,version,verify = STUDIES[name]
    base = root/folder/'results'
    source = base/(file+'.json')
    require(not any(t.is_symlink() for t in (root/folder,base,source)), 'Invalid report path')
    doc = read(source)
    require(doc['method']==version(root), 'Changed report evidence')
    prior,_,rows,original = center_lock.verify(root,root/center_train.FOLDER)
    earlier = root/center_train.FOLDER/'results'
    check = read(earlier/'recheck.json')
    require(check['code']==digest(Path(audit.__file__)) and
            check['source']==digest(earlier/'clinical.json'), 'Missing L1 verification')
    locked = verify(root)
    coverage = [r['accepted'] for r in rows]
    if name=='T2':
        fields = read(root/'transformer-input/index.json')['fields']
        transformer_fields(rows,fields,doc['flow'])
        coverage = [r['accepted'] for r in fields]
    elif name=='L5':
        failures = locked['failures']
        coverage = [v is None for v in failures]
        for g in CENTERS:
            counts = Counter(f or 'accepted' for r,f in zip(rows,failures,strict=True)
                             if r['origin']['center']==g)
            require(doc['counts'][g]==dict(counts), 'Shape failures changed')
    else:
        require(not (base/'maps.json').is_symlink() and digest(base/'maps.json')==doc['evidence'],
                'Local map file changed')
        local_maps(rows,read(base/'maps.json'),locked['raw'],doc['maps'])
    receipt = audit_result(rows,name,locked,prior,original,coverage,doc)
    require(verify(root)==locked and read(source)==doc and doc['method']==version(root),
            'Evidence changed during check')
    center_capture.store(base/'recheck.json',dict(study=name,source=digest(source),
                         code=digest(Path(__file__)),reference=digest(earlier/'recheck.json'),
                         reconstruction=digest(Path(audit.__file__)),**receipt))
    print(name,'reconstructed',receipt['verified'],'summaries on',receipt['records'],'records')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('name',choices=STUDIES)
    os.umask(0o077)
    args = cli.parse_args()
    run(args.root,args.name)
