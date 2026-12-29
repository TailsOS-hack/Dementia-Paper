"""WHV-L1. Recount E and V map comparisons and fixed-calibration ablations."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from statistics import median, stdev

import numpy as np
from scipy.special import expit

from cortex.study import center_audit as audit, center_experiments as ex
from cortex.study import center_trace_check as check
from cortex.study.prepare import require

KINDS = ('E','V')
REMOVALS = {'E':('limited',),'V':('limited','without_local')}
OBSERVATIONS = (
    'pool_difference reconstruction gradient.signal gradient.intensity_inside gradient.other '
    'map.parity map.error map.peak map.positive map.profile.share map.profile.positive map.profile.decile '
    'map.profile.mask.outside map.profile.mask.boundary map.profile.mask.inside_boundary_fraction '
    'map.profile.mask.positive_fraction full.raw full.p limited.raw limited.p terms.intercept '
    'terms.regional terms.local terms.global_term edit.count edit.fraction edit.low.tissue_mismatch '
    'edit.low.occupancy_mismatch edit.random.tissue_mismatch edit.random.occupancy_mismatch '
    'edit.random.fraction').split()+[
        f'edit.{a}.{v}' for v in 'high low random relative vs_low absolute dose matched_dose'.split()
        for a in ('intensity','all')]
PAIR = ('map.profile.positive map.profile.decile map.profile.mask.outside edit.all.relative '
        'edit.intensity.relative edit.all.absolute edit.intensity.absolute').split()


def close(a,b):
    require(math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1.e-10,abs_tol=2.e-11),
            'Summary value changed')


def item(row,key):
    for k in key.split('.'):
        if row is None:
            return None
        if k=='edit' and 'edit' not in row and row['map'] is None:
            return None
        row = row[k]
    return row


def effect(row):
    """Directional and absolute changes have different definitions."""
    for name in ('intensity','all'):
        d = row[name]
        require(all(math.isfinite(x) for x in d.values()) and min(d['dose'],d['matched_dose'])>=0 and
                all(-1.<=d[k]<=1. for k in ('random','high','low','absolute')),
                'Impossible intervention size')
        close(d['relative'],d['high']-d['random'])
        close(d['vs_low'],d['high']-d['low'])
        # The mean absolute control change cannot be smaller than the absolute mean.
        require(abs(d['random'])-1.e-12<=abs(d['high'])-d['absolute']<=1.+1.e-12,
                'Inconsistent absolute contrast')
    for key in ('low','random'):
        match = row[key]
        # An oblique integration cell can contain more than one unit of mass.
        require(0<=match['tissue_mismatch']<=1 and 0<match['fraction']<=1 and
                math.isfinite(match['occupancy_mismatch']) and match['occupancy_mismatch']>=0,
                'Invalid matching summary')
    require(row['count']>0 and 0<row['fraction']<=1 and
            row['all']['dose']+1.e-10>=row['intensity']['dose'] and
            row['all']['matched_dose']+1.e-10>=row['intensity']['matched_dose'],
            'Invalid count, fraction or matched dose')


def verify_map(row,k,components,spec):
    z,p = audit.scores(components,spec)
    actual = row['full']
    require(actual['raw']==z and actual['p']==(p if math.isfinite(p) else None),
            'Attribution scores are not the omitted scores')
    t = row['terms']
    a,b = t['intercept']+t['regional'],t['global_term']
    require(set(t)=={'regional','intercept','global_term','local'} and
            0<=row['pool_difference']<=2.e-4 and 0<=row['reconstruction']<1.e-4,
            'Changed term or pooling check')
    require(abs(a+b+t['local']-z)<=row['reconstruction']+2.e-5 and (k=='V' or t['local']==0.),
            'Contributions do not reconstruct the score')
    require(('without_local' in row)==(k=='V'), 'Unexpected local component')
    for variant in ('full',*REMOVALS[k]):
        v = row[variant]
        target = {'full':z,'limited':a,'without_local':a+b}[variant]
        require(abs(v['raw']-target)<=1.e-4, 'Removed terms do not match reduced output')
        if spec['slope'] is None:
            require(v['p'] is None and v['call'] is None, 'Invalid uncalibrated decision')
        else:
            require(0<=v['p']<=1 and abs(v['p']-expit(spec['slope']*v['raw']+spec['offset']))<=1.e-6,
                    'Ablation changed calibration')
            cut = spec['threshold']
            require(v['call'] is (None if cut is None else bool(v['p']>=cut)), 'Changed call')
    g = row['gradient']
    channels = g['by_channel']
    require(len(channels)==10 and min(channels)>=0 and len(g['axes'])==3 and
            0<=g['intensity_inside']<=g['signal']+1.e-9, 'Invalid derivatives')
    close(g['signal'],channels[0])
    close(g['other'],math.fsum(channels[1:]))
    for axis in g['axes']:
        require(0<=axis['active']<=axis['any']<=axis['planes']<=64, 'Invalid model axes')
        close(axis['total'],g['intensity_inside'])
    m = row['map']
    require((m is None)==(spec['slope'] is None), 'Attribution availability changed')
    if m is None:
        require(row.get('edit') is None, 'Intervened without calibrated output')
        return
    require(0<=m['parity']<=1.e-6 and 0<=m['error']<=1.e-7+1.e-4*m['peak'] and
            math.isfinite(m['peak']) and m['peak']>=0, 'Failed analytical comparison')
    profile = m['profile']
    for r in (profile,profile['mask']):
        for key,value in r.items():
            if key!='mask' and value is not None:
                require(0<=value<=1, 'Map proportion outside unit interval')
    if row['edit'] is not None:
        effect(row['edit'])


def confirm(values,w,info):
    """Recount each observed participant, never a number of image blocks."""
    x = np.array(values,dtype='d')
    seen = np.isfinite(x)
    a = x[seen].tolist()
    require(not np.any(np.isinf(x)) and
            (len(a),len(values)-len(a))==(info['n'],info['missing']), 'Availability mismatch')
    for k,v in [('minimum',min(a,default=None)),('maximum',max(a,default=None)),
                ('median',median(a) if a else None),('sd',stdev(a) if len(a)>1 else None)]:
        if v is None:
            require(info[k] is None, 'Undefined summary')
        else:
            close(info[k],v)
    den = w[seen].sum(axis=0)
    # For disparate feature scales compare quantiles in relative units. Keep
    # the original scale when checking whether the distribution is constant.
    num = np.zeros(w.shape[1],'d')
    for wt,val in zip(w,x,strict=True):
        if math.isfinite(val):
            num += wt*val
    draws = audit.quotient(num,den)
    present = np.sort(draws[1:][np.isfinite(draws[1:])])
    constant = bool(len(present) and present[-1]-present[0]<1.e-12)
    require((info['valid'],info['constant'],info['total'])==(len(present),constant,len(draws)-1),
            'Changed uncertainty or support')
    if a:
        close(info['estimate'],math.fsum(a)/len(a))
    else:
        require(info['estimate'] is None, 'Unexpected estimate')
    if a and len(present)>1:
        for b,q in zip(info['ci'],(25,975),strict=True):
            close(b,audit.quantile(present,q))
    else:
        require(info['ci'] is None, 'Unexpected interval')


def extract(d,k):
    return item(d,k) if d['accepted'] else None


def summarize_rows(rows,w,table):
    count = 0
    for k in KINDS:
        reports = table['models'][k]
        require(set(reports['fields'])==set(OBSERVATIONS) and len(reports['axes'])==3,
                'Map fields changed')
        for s in OBSERVATIONS:
            v = [extract(d,k+'.'+s) for d in rows]
            confirm(v,w,reports['fields'][s])
            count += 1
        for j,z in enumerate(reports['axes']):
            a = [d[k]['gradient']['axes'][j] for d in rows if d['accepted']]
            require(z=={s:sum(t[s] for t in a) for s in ('planes','any','active')},'Axes changed')
    pairs = table['paired']
    require(set(pairs)=={'rank','dice',*['V-E.'+s for s in PAIR]}, 'Different map comparisons')
    for label in ('rank','dice'):
        v = [extract(d,'agreement.'+label) for d in rows]
        require(all((-1 if label=='rank' else 0)<=x<=1 for x in v if x is not None),
                'Invalid agreement')
        confirm(v,w,pairs[label])
        count += 1
    for key in PAIR:
        v = []
        for d in rows:
            e,b = [extract(d,k+'.'+key) for k in KINDS]
            v.append(None if e is None or b is None else b-e)
        confirm(v,w,pairs['V-E.'+key])
        count += 1
    return count


def ablations(rows,spec,w,y,ages,table):
    results = {}
    checks = 0
    for k in KINDS:
        for variant in ('full',*REMOVALS[k]):
            info = table['models'][k]['ablations'][variant]
            def field(part):
                return np.asarray([extract(d,k+'.'+variant+'.'+part) for d in rows],float)
            results[k+'_'+variant] = audit.metrics(
                y,ages,w,field('raw'),field('p'),spec[k],info)
            if variant=='full':
                continue
            for part in ('raw','p','call'):
                v = []
                for d in rows:
                    a = extract(d,k+'.full.'+part)
                    b = extract(d,k+'.'+variant+'.'+part)
                    v.append(None if a is None or b is None else abs(int(a)-int(b))
                             if part=='call' else abs(a-b))
                summary = info[part+'_change']
                if part=='call':
                    require(summary['changed']==sum(t for t in v if t is not None),
                            'Changed call count')
                confirm(v,w,summary)
                checks += 1
    return results,checks


def compare(curves,table):
    models = {k+'_'+name for k in KINDS for name in ('full',*REMOVALS[k])}
    require(set(curves)==set(table['models'])==models and
            set(table['contrasts'])=={'E_full-E_limited','V_full-V_limited','V_full-V_without_local'},
            'Changed ablation comparisons')
    checks = 0
    for category in ('models','contrasts'):
        for name,data in table[category].items():
            left,_,right = name.partition('-')
            require(set(curves[left])==set(data), 'Changed metric set')
            for key,interval in data.items():
                v = curves[left][key]
                audit.summary(v-curves[right][key] if right else v,interval)
                checks += 1
    return checks


def check_maps(rows,data,rules,raw,doc,reps=10_000):
    require(len(rows)==len(data)==len(raw) and ex.canonical(data)==doc['observations']
            and doc['reps']==reps and set(doc['groups'])==set(audit.GROUPS), 'Changed map report')
    scores = {}
    stats = comparisons = assessed = edited = paired = 0
    for j,c in enumerate(audit.GROUPS):
        mask = str(7-audit.BITS[c])
        recipe = rules[mask]['models']
        group = [r for r in rows if r['origin']['center']==c]
        local = [data[r['i']] for r in group]
        table = doc['groups'][c]
        valid = 0
        for r,d in zip(group,local,strict=True):
            require(d['accepted'] is r['accepted'],'Changed rejection')
            if not r['accepted']:
                require(d==dict(accepted=False,failure=r['failure']), 'Failure reason changed')
                continue
            valid += 1
            for k in KINDS:
                components = raw[r['i']][mask][k]
                verify_map(d[k],k,components,recipe[k])
                assessed += 1
                edited += int(d[k].get('edit') is not None)
            require((d['agreement'] is not None)==all(d[k]['map'] is not None for k in KINDS),
                    'Unavailable comparison')
            paired += int(all(d[k].get('edit') is not None for k in KINDS))
        require((len(group),valid)==(table['n'],table['scored']),'Incorrect map availability')
        y = np.asarray([r['origin']['y'] for r in group])
        ages = np.asarray([r['origin']['age'] for r in group],float)
        w = audit.weights(y,1091+j,reps)
        stats += summarize_rows(local,w,table)
        scores[c],n = ablations(local,recipe,w,y,ages,table)
        stats += n
        comparisons += compare(scores[c],table['classification'])
    merged = {k:{m:sum(scores[c][k][m] for c in scores)/3 for m in s}
              for k,s in scores[audit.GROUPS[0]].items()}
    comparisons += compare(merged,doc['overall'])
    require(2*sum(r['accepted'] for r in rows)==assessed, 'Wrong number of explanations')
    return dict(records=len(rows),scored_models=assessed,edits=edited,paired=paired,
                descriptive=stats,ablation_metrics=comparisons,resamples=reps)


def run(root):
    doc,rows,observations,rules,raw = check.read_source(root,ex)
    data = [r['result'] for r in observations]
    results = check_maps(rows,data,rules,raw,doc)
    check.save(root,ex,__file__,doc,results,observations)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    os.umask(0o077)
    run(cli.parse_args().root)
