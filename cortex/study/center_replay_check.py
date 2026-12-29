"""WHV-L1. Reconstruct stress, MCI, repeat-scan and motion results without inference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import math
import os
from pathlib import Path

import numpy as np
from scipy.special import expit

from cortex.study import (center_audit as a, center_experiments as ex, center_lock,
                          center_map_check, center_stress, center_technical,
                          center_train, quality_holdout)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

STUDIES = ('stress','mci','harmony','motion')
ARM = a.NEURAL
PAIR = ('E','V')
VIEWS = ('original','field','resolution','motion')
SCANS = ('standard','headmotion1','headmotion2')
MOMENTS = ('raw_ref','raw_alt','score_ref','score_alt')


def verify_prediction(d,rule):
    require(set(d)=={'raw','p','call'} and math.isfinite(d['raw']), 'Invalid held-out finding')
    if rule['slope'] is None:
        require(d['p'] is d['call'] is rule['threshold'] is None, 'Score without calibration')
        return
    p = d['p']
    require(p is not None and 0<=p<=1 and
            abs(p-expit(d['raw']*rule['slope']+rule['offset']))<=1.e-6, 'Inconsistent calibration')
    t = rule['threshold']
    require(d['call'] is (None if t is None else bool(p>=t)), 'Decision mismatch')


def available_mean(values,w):
    x = np.asarray(values,float)
    good = np.isfinite(x)
    require(len(x)==len(w) and not np.any(np.isinf(x)), 'Bad mean inputs')
    return a.quotient(np.sum(x[good,None]*w[good],axis=0),w[good].sum(0))


def stress(rows,reports,policy,reps=10_000):
    y = np.asarray([r['y'] for r in rows])
    n = len(rows)
    require(len({r['i'] for r in rows})==n and (n,int(y.sum()),reps,3)==
            (reports['people'],reports['ad'],reports['reps'],reports['views']) and
            set(reports['analysis'])==set(ARM), 'Wrong challenge size or models')
    w = a.weights(y,81432,reps)
    diffs = {}
    checked = 0
    for r in rows:
        views = r['scores']
        require(set(views)==set(VIEWS) and set(views['original'])==set(ARM), 'Missing paired input')
        for outcomes in views.values():
            require(not outcomes or set(outcomes)==set(ARM), 'Different missingness by model')
            for k,d in outcomes.items():
                verify_prediction(d,policy[k])
    for k in ARM:
        source = reports['analysis'][k]
        require(set(source['conditions'])==set(VIEWS), 'Wrong views')
        observed = {}
        estimates = {}
        for key in VIEWS:
            section = source['conditions'][key]
            def vector(name):
                return np.asarray([r['scores'][key].get(k,{}).get(name) for r in rows],float)
            z,p,b = vector('raw'),vector('p'),vector('call')
            valid = np.isfinite(z)
            require((valid.sum(),n-valid.sum())==(section['available'],section['missing']),
                    'Challenge availability changed')
            positive,negative = z[(y==1)&valid],z[(y==0)&valid]
            count = len(positive)*len(negative)
            numerator = sum(float(u>v)+.5*float(u==v) for u in positive for v in negative)
            a.equal(section['auroc'],numerator/count if count else None)
            for rule in a.RULES:
                v,t = (expit(z),.5) if rule=='zero' else (p,policy[k][rule])
                values = a.decision(y,w,v,t,section[rule])
                if rule=='threshold':
                    estimates[key] = values['balanced_accuracy']
            if key=='original':
                base = (z,p,b)
                continue
            changes = dict(raw_drift=abs(z-base[0]),drift=abs(p-base[1]),
                           signed=p-base[1],flip=abs(b-base[2]))
            for name,vals in changes.items():
                seen = np.isfinite(vals)
                items = [float(v) if ok else None for v,ok in zip(vals,seen,strict=True)]
                info = section['change'][name]
                center_map_check.confirm(items,w,info)
                if name=='flip':
                    require(info['changed']==int(vals[seen].sum()), 'Flip count changed')
                checked += 1
                observed.setdefault(name,[]).append(vals)
        metrics = dict(clean=estimates['original'],
                       stressed=sum(estimates[v] for v in VIEWS[1:])/3.)
        a.summary(metrics['stressed'],source['mean']['balance'])
        a.summary(metrics['stressed']-metrics['clean'],source['mean']['difference'])
        checked += 2
        for name,series in observed.items():
            # Propagate a missing value for any of the three conditions.
            x = sum(series)/3.
            center_map_check.confirm([t if math.isfinite(t) else None for t in x],w,source['mean'][name])
            metrics[name] = available_mean(x,w)
            checked += 1
        diffs[k] = metrics
    for key in ('B-A','E-B','V-E'):
        left,right = key.split('-')
        for name,v in diffs[left].items():
            a.summary(v-diffs[right][name],reports['contrasts'][key][name])
            checked += 1
    return dict(people=n,views=3*n,summaries=checked,
                supported=sum(bool(r['scores'][v]) for r in rows for v in VIEWS[1:]))


def verify_quartiles(x,values):
    if not x:
        require(values is None, 'Invented quartiles')
        return
    ordered = sorted(x)
    for q,est in zip((250,500,750),values,strict=True):
        a.equal(a.quantile(ordered,q),est)


def descriptive(v,d,reps):
    values = sorted(x for x in v if x is not None)
    n = len(values)
    require((d['n'],d['missing'])==(n,len(v)-n), 'Unmatched MCI count')
    a.equal(d['mean'],math.fsum(values)/n if n else None)
    if not n:
        require(d['iqr'] is d['median'] is d['ci'] is None, 'Unidentified MCI result')
        return
    verify_quartiles(values,[d['iqr'][0],d['median'],d['iqr'][1]])
    if n==1:
        require(d['ci'] is None, 'Interval with one observation')
        return
    kept = np.array([x for x in v if x is not None])
    rng = np.random.Generator(np.random.PCG64(4816))
    indices = rng.integers(n,size=(reps,n))
    means = np.sort(sum(kept[z] for z in indices.T)/n)
    for level,bound in zip((25,975),d['ci'],strict=True):
        a.equal(a.quantile(means,level),bound)


def mci(rows,doc,rules,reps=10_000):
    """Only a source, eligibility, predicted scores and map matching can be present."""
    ok = []
    for r in rows:
        fields = {'accepted','source'}
        if r['accepted']:
            fields.update(('scores','maps','agreement'))
        require(set(r)==fields, 'Unpermitted field in secondary analysis')
        if not r['accepted']:
            continue
        require(set(r['scores'])==set(ARM) and
                set(r['maps'])=={k for k in PAIR if rules[k]['slope'] is not None},
                'Inconsistent MCI eligibility')
        for k,v in r['scores'].items():
            verify_prediction(v,rules[k])
        for v in r['maps'].values():
            require(set(v)=={'parity','positive','top'} and 0<=v['parity']<=1.e-6 and
                    all(type(v[t]) is bool for t in ('positive','top')), 'Map information changed')
        ag = r['agreement']
        require((ag is None)==(len(r['maps'])<2) and
                (ag is None or (set(ag)=={'rank','dice'} and
                 all(ag[k] is None or minimum<=ag[k]<=1 for k,minimum in [('dice',0),('rank',-1)]))),
                'Unsupported map comparison')
        ok.append(r)
    n = len(rows)
    require((n,len(ok),n-len(ok))==(doc['eligible'],doc['accepted'],doc['failed']) and
            set(doc['models'])==set(ARM), 'Wrong MCI denominator')
    for k in ARM:
        v = doc['models'][k]
        x = [r['scores'][k]['p'] for r in ok if r['scores'][k]['p'] is not None]
        require(v['available']==len(x), 'Changed MCI score count')
        verify_quartiles(x,v['quartiles'])
        t = rules[k]['threshold']
        d = v['decisions']
        if t is None:
            require(d is None, 'No cutoff for a decision')
        else:
            p = sum(s>=t for s in x)
            require(d is not None and (n,len(x),n-len(x),p)==
                    (d['eligible'],d['scored'],d['failed'],d['above']), 'MCI decision count changed')
            verify_quartiles(x,d['quartiles'])
            a.equal(d['fraction'],p/len(x) if x else None)
            if x:
                a.endpoint(p,len(x),d['interval'])
            else:
                require(d['interval'] is None, 'Unsupported decision interval')
        if k in PAIR:
            items = [r['maps'][k] for r in ok if k in r['maps']]
            require((len(items),sum(i['positive'] for i in items),sum(i['top'] for i in items),
                     max((i['parity'] for i in items),default=None))==
                    (v['maps'],v['positive'],v['top'],v['parity']), 'Changed map counts')
    for left,right in [('B','A'),('V','E')]:
        sub = []
        for r in rows:
            x,y = [r.get('scores',{}).get(k,{}).get('p') for k in (left,right)]
            sub.append(x-y if None not in (x,y) else None)
        descriptive(sub,doc['paired'][left+'-'+right],reps)
    for metric in ('rank','dice'):
        v = [(r.get('agreement') or {}).get(metric) for r in rows]
        descriptive(v,doc['maps'][metric],reps)
    return dict(people=n,supported=len(ok),summaries=4)


def mean(x):
    return None if not x or None in x else math.fsum(x)/len(x)


def one_person(left,right,denom):
    """Build a single vector per person from complete paired scores."""
    require(left and len(left)==len(right), 'Missing counterpart')
    data = {}
    for name,key in [('raw','raw'),('score','p'),('high','call')]:
        v = [r[key] for r in left]
        w = [r[key] for r in right]
        data[name+'_ref'],data[name+'_alt'] = mean(v),mean(w)
        change = [None if a0 is None or b0 is None else float(b0)-float(a0)
                  for a0,b0 in zip(v,w,strict=True)]
        shift = mean([abs(q) if q is not None else None for q in change])
        if key=='call':
            data['flip'] = shift
        else:
            prefix = '' if key=='p' else 'raw_'
            data[prefix+'signed'] = mean(change)
            data[prefix+'drift'] = shift
    data['normalizer'] = denom
    return data


def grouped(rows,kind):
    """Assign scanner and motion pairs without using a saved group table."""
    users = defaultdict(list)
    for r in rows:
        users[r['person']].append(r)
    groups = []
    lost = Counter()
    pairs = possible = total = 0
    for person in sorted(users):
        group = users[person]
        if kind in SCANS[1:]:
            conditions = {r['condition']:r for r in group}
            require(len(conditions)==len(group) and set(conditions)<=set(SCANS) and
                    'standard' in conditions, 'Repeated condition or no reference')
            total += 1
            possible += 1
            if kind not in conditions:
                lost['unacquired'] += 1
                continue
            first,last = conditions['standard'],conditions[kind]
            if 'scores' not in first or 'scores' not in last:
                reason = ('motion_failed' if 'scores' in first else 'standard_failed'
                          if 'scores' in last else 'both_failed')
                lost[reason] += 1
                continue
            visits = [first,last]
        else:
            require(kind in ('across','within') and all(r['condition']=='repeat' for r in group),
                    'Unexpected scanner phase')
            if kind=='across':
                visits = sorted([r for r in group if r['run']==1],key=lambda r:r['scanner'])
                require(len(visits)==len({r['scanner'] for r in visits})==6, 'Wrong scanner set')
            else:
                several = {r['scanner'] for r in group if r['run']!=1}
                if not several:
                    continue
                visits = sorted([r for r in group if r['scanner'] in several],key=lambda r:r['run'])
                require(len(several)==1 and [r['run'] for r in visits]==list(range(1,7)),
                        'Ambiguous repeated series')
            possible += 15
            total += 1
        good = [r['scores'] for r in visits if 'scores' in r]
        if len(good)<2:
            lost['insufficient_scans'] += 1
            continue
        pairs += math.comb(len(good),2)
        d = {}
        for k in PAIR:
            seq = [r[k] for r in good]
            if kind=='across':
                denom = float(np.mean([v['raw'] for v in seq]))
            else:
                denom = visits[0].get('scores',{}).get(k,{}).get('raw')
            x,y = zip(*combinations(seq,2),strict=True)
            d[k] = one_person(x,y,denom)
        groups.append(d)
    return groups,dict(people=total,pairs=pairs,possible=possible,
                       contributing=len(groups),losses=dict(lost))


def technical_values(g,k,draws):
    """Sample people, with paired roles and both models kept together."""
    out = {}
    for key in g[0][k]:
        v = np.asarray([r[k][key] for r in g],float)
        normal = key=='normalizer'
        require(not np.isinf(v).any() and (normal or np.isfinite(v).all() or np.isnan(v).all()),
                'Partial score loss')
        table = v[draws]
        if not normal:
            out[key] = table.mean(axis=1)
        if key in MOMENTS or normal:
            sd = np.full(len(draws),np.nan)
            if len(v)>1 and np.isfinite(v).all():
                errors = table-table.mean(axis=1)[:,None]
                sd = np.sqrt(np.sum(errors**2,axis=1)/(len(v)-1))
                if normal:
                    sd[(table==table[:,:1]).all(axis=1)] = 0.
            out['reference_sd' if normal else key+'_sd'] = sd
    out['relative'] = a.quotient(out['raw_drift'],out['reference_sd'])
    return out


def technical(rows,doc,mode,policy,reps=10_000):
    require(mode in ('harmony','motion'), 'Invalid repeat study')
    errors = []
    for r in rows:
        keys = {'person','condition'}
        if mode=='harmony':
            keys.update(('scanner','run'))
        if 'scores' in r:
            keys.update(('scores','error'))
            require(set(r['scores'])==set(PAIR) and 0<=r['error']<=1.e-6,
                    'Wrong scores or comparator error')
            errors.append(r['error'])
            for k in PAIR:
                verify_prediction(r['scores'][k],policy[k])
        require(set(r)==keys, 'Unexpected field on volunteer')
    conditions = ('across','within') if mode=='harmony' else SCANS[1:]
    require(set(doc['conditions'])==set(conditions) and
            (doc['acquired'],doc['scored'],doc['failed'],doc['replays'],doc['reps'])==
            (len(rows),len(errors),len(rows)-len(errors),max(errors,default=None),reps),
            'Wrong technical flow')
    counts = {}
    checked = 0
    for j,c in enumerate(conditions):
        info = doc['conditions'][c]
        grouped_data,flow = grouped(rows,c)
        require(flow=={k:v for k,v in info.items() if k!='analysis'}, 'Changed pairing or loss')
        count = len(grouped_data)
        counts[c] = dict(people=flow['people'],eligible=count,pairs=flow['pairs'])
        result = info['analysis']
        if not count:
            require(result is None, 'Analysis without observations')
            continue
        draws = np.empty((reps+1,count),dtype=np.int64)
        draws[0] = np.arange(count)
        draws[1:] = np.random.default_rng(67190+j).integers(count,size=(reps,count))
        values = {k:technical_values(grouped_data,k,draws) for k in PAIR}
        require(set(result['models'])==set(PAIR) and set(result['contrasts'])=={'V-E'},
                'Different model comparison')
        for label in ('E','V','V-E'):
            data = result['contrasts']['V-E'] if label=='V-E' else result['models'][label]
            require(set(data)==set(values['V']), 'Incomplete technical estimates')
            for field,z in data.items():
                arr = values[label][field] if label in PAIR else values['V'][field]-values['E'][field]
                a.summary(arr,z)
                checked += 1
    return dict(acquired=len(rows),people=len({r['person'] for r in rows}),
                supported=len(errors),conditions=counts,summaries=checked)


def check_original(root,rows,participants,predictions,rules):
    x = read(root/'p2/assessment/index.json')
    accepted = {(r['i'],r['view']):r['accepted'] for r in x['rows']}
    sources = [r for r in participants if r['origin']['center']=='Besga']
    require(len(sources)==len(rows)==32, 'Wrong number of sources')
    for base,r in zip(sources,rows,strict=True):
        require(set(r)=={'i','scores','y'} and base['accepted'] and
                r['y']==base['origin']['y'] and r['i']==base['i'], 'Incorrect Besga linkage')
        for v in VIEWS[1:]:
            require(accepted[base['origin']['index'],v] is bool(r['scores'][v]),
                    'Changed stress failure')
        for k in ARM:
            z,p = a.scores(predictions[r['i']]['6'][k],rules[k])
            reference = r['scores']['original'][k]
            require(reference['raw']==z and reference['p']==(p if math.isfinite(p) else None),
                    'Original score changed')


def check_volunteers(root,rows,mode):
    people = {}
    if mode=='harmony':
        roster = read(root/'harmony-tensors/index.json')['scans']
        source = roster
    else:
        roster = quality_holdout.audit(root)
        source = read(root/'motion-scores/index.json')['rows']
    for expected,observed,r in zip(roster,source,rows,strict=True):
        i = people.setdefault(expected['participant'],len(people))
        if mode=='harmony':
            require((i,'repeat',expected['run'],expected['scanner'],expected['accepted'])==
                    (r['person'],r['condition'],r['run'],r['scanner'],'scores' in r),
                    'Scanner visit changed')
        else:
            require((i,expected['condition'],expected['digest'],observed['explained'])==
                    (r['person'],r['condition'],observed['digest'],'scores' in r),
                    'Motion reference changed')
    require((len(rows),len(people))==((165,20) if mode=='harmony' else (436,148)),
            'Incorrect volunteer cohort')


def run(root,mode):
    where = root/center_train.FOLDER
    folder = where/'results'
    source = folder/(mode+'.json')
    records = folder/(mode+'-records.json')
    require(not any(p.is_symlink() for p in (where,folder,source,records)), 'Unexpected input link')
    doc,rows = read(source),read(records)
    method = center_stress.method if mode in ('stress','mci') else center_technical.track
    require(doc['method']==method(root,mode) and doc['records']==ex.canonical(rows),
            'Changed inputs or results')
    seal,_,participants,predictions = center_lock.verify(root,where)
    rules = seal['calibrations']['6' if mode=='stress' else '7']['models']
    if mode=='stress':
        check_original(root,rows,participants,predictions,rules)
        checks = stress(rows,doc,rules)
    elif mode=='mci':
        originals = read(root/'mci/index.json')['scans']
        counts = Counter(r['source'] for r in rows)
        require(sorted(counts.values())==[5,10] and set(counts)==set(doc['private_sources']) and
                all((r['source'],r['accepted'])==(b['source'],b['accepted']) and 'y' not in b
                    for r,b in zip(rows,originals,strict=True)), 'Wrong MCI links')
        checks = mci(rows,doc['combined'],rules)
        for name,summary in doc['private_sources'].items():
            mci([r for r in rows if r['source']==name],summary,rules)
        checks.update(groups=len(counts))
    else:
        check_volunteers(root,rows,mode)
        checks = technical(rows,doc,mode,rules)
    require(rows==read(records) and doc==read(source) and doc['method']==method(root,mode),
            'Report changed during check')
    proof = dict(method=mode,results=checks,summary=digest(source),records=digest(records),
                 code=digest(Path(__file__)),metrics=digest(Path(a.__file__)),
                 paired=digest(Path(center_map_check.__file__)))
    ex.pin(folder/(mode+'-recheck.json'),proof)
    print('Verified',mode,checks)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('mode',choices=STUDIES)
    os.umask(0o077)
    args = cli.parse_args()
    run(args.root,args.mode)
