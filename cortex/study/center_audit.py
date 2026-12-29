"""Rebuild WHV-L1 tables from locked out-of-group logits. No fitting or tuning."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from scipy.stats import binom
import torch

from cortex import inference
from cortex.study import center_lock, center_report, center_statistics, center_train, freeze
from cortex.study.cache import write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

GROUPS = ('Besga', 'COB', 'CLB')
BITS = dict(zip(GROUPS, (1, 2, 4), strict=True))
NEURAL = ('A', 'B', 'E', 'V')
KINDS = (*NEURAL, 'R', 'J', 'M', 'Q', 'T', 'T_all')
DIFFS = ('B-A', 'E-B', 'V-E', 'V-R', 'V-J', 'E-R', 'V-Q', 'V-M', 'V-T', 'V-T_all',
         'E-P1', 'V-P1')
RULES = ('threshold', 'balanced', 'zero')
FIELDS = ('sensitivity', 'specificity', 'balanced_accuracy', 'accuracy',
          'accepted_balanced_accuracy', 'call_fraction')


def equal(a,b,tol=2e-11):
    if a is None or b is None:
        require(a is b, 'Unavailable quantity changed')
    else:
        require(math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tol, 'Result mismatch')


def scores(components,spec):
    """Preserve the actual float32 comparison at a threshold, including ties."""
    if components is None:
        return math.nan, math.nan
    require(len(components) in (1,3) and all(map(math.isfinite,components)), 'Bad score vector')
    a,b = spec['slope'],spec['offset']
    if len(components)==1:
        z = components[0]
        return z, float(expit(a*z+b)) if a is not None else math.nan
    # One reduction per example. Vectorized sigmoid kernels can round differently.
    mean = torch.tensor(components,dtype=torch.float32).reshape(3,1).mean(0)
    return float(mean.item()), float((mean*a+b).sigmoid().item()) if a is not None else math.nan


def operating(labels,probabilities):
    """Process a complete tied block at a time in decreasing score order."""
    labels = list(labels)
    ad,cn = sum(labels),len(labels)-sum(labels)
    values = {}
    for y,p in zip(labels,probabilities,strict=True):
        require(y in (0,1) and (math.isnan(p) or 0<=p<=1), 'Invalid calibration pair')
        if math.isfinite(p):
            values.setdefault(p,[0,0])[y] += 1
    require(ad and cn, 'Missing calibration class')
    if len(values)<2:
        return None,None
    left = sum(pair[0] for pair in values.values())
    true = 0
    best = None
    target = None
    for value in sorted(values,reverse=True):
        neg,pos = values[value]
        true += pos
        left -= neg
        # The first feasible cutoff maximizes specificity and then the cutoff.
        if target is None and true >= (ad*9+9)//10:
            target = value
        candidate = (true*cn + left*ad,true,value)
        if best is None or candidate>best:
            best = candidate
    return target,best[-1]


def certificate(z,y,a,b):
    """Upper bound on excess penalized calibration loss by a feasible gradient."""
    require(a>=.01 and math.isfinite(b) and math.isfinite(a), 'Invalid calibration line')
    residual = [float(expit(a*x+b))-target for x,target in zip(z,y,strict=True)]
    slope = math.fsum(x*r for x,r in zip(z,residual,strict=True)) + a-1
    offset = math.fsum(residual) + .25*b
    # Minimize the tangent plus the exact two penalty quadratics on a >= .01.
    da = max(.01-a,-slope)
    bound = -(da*slope+.5*da**2) + 2*offset**2
    require(0<=bound<=1e-6, 'Calibration optimality is unverified')
    return bound


def calibration(rows,predictions,recipes):
    """Identify each training set via its complement, independently of the split API."""
    require(set(recipes)=={'3','5','6','7'} and len(rows)==len(predictions), 'Wrong calibration sets')
    scopes = [BITS[r['origin']['center']] for r in rows]
    actual = []
    for i,(bit,r,s) in enumerate(zip(scopes,rows,predictions,strict=True)):
        complement = 7-bit
        require(i==r['i'] and set(s)=={str(k) for k in (1,2,4,complement) if k!=bit},
                'Fold membership changed')
        for v in s.values():
            require(set(v)==(set(KINDS) if r['accepted'] else {'T_all'}), 'Changed coverage')
            require(all(len(p)==(3 if k in NEURAL else 1) for k,p in v.items()), 'Changed seed count')
    for key,record in recipes.items():
        mask = int(key)
        pairs = [[i, mask-b] for i,b in enumerate(scopes) if b&mask]
        require(record['mask']==mask and record['source']==pairs and set(record['models'])==set(KINDS),
                'Calibration contains another group or predictor')
        labels = [rows[i]['origin']['y'] for i,_ in pairs]
        for kind,params in record['models'].items():
            z,p = zip(*(scores(predictions[i][str(m)].get(kind),params) for i,m in pairs),strict=True)
            valid = [(v,t) for v,t in zip(z,labels,strict=True) if math.isfinite(v)]
            require((params['n'],params['ad'],params['available'],params['positive_available'])==
                    (len(labels),sum(labels),len(valid),sum(t for _,t in valid)), 'Calibration denominator')
            cuts = operating(labels,p)
            require(cuts==(params['threshold'],params['balanced']), 'Cutoff or tie mismatch')
            if params['slope'] is not None:
                zz,yy = zip(*valid,strict=True)
                actual.append(certificate(zz,yy,params['slope'],params['offset']))
                require(params['failure']==(None if cuts[0] is not None else 'infeasible threshold'),
                        'Wrong calibration status')
            else:
                require(params['offset'] is None and params['failure'] in
                        ('insufficient variation or classes','calibration failed'), 'Calibration status')
    return dict(sets=len(recipes),models=len(recipes)*len(KINDS),verified_fits=len(actual),
                maximum_objective_gap=max(actual,default=None))


def quotient(a,b):
    num,den = np.broadcast_arrays(a,b)
    return np.divide(num,den,out=np.full(num.shape,np.nan),where=den>0)


def weights(y,seed,count):
    rng = np.random.Generator(np.random.PCG64(seed))
    w = np.ones((len(y),count+1),dtype=np.int32)
    for value in (0,1):
        ids = np.flatnonzero(y==value)
        n = len(ids)
        require(0<n<5000, 'Unusable class')
        w[ids,1:] = rng.multinomial(n,[1./n]*n,size=count).T
        require((w[ids].sum(axis=0)==n).all(), 'Corrupted resampling stratum')
    return w


def ranks(y,age,z,w,matched):
    """Accumulate twice the favorable counts using sparse integer products."""
    a = np.flatnonzero((y==1)&np.isfinite(z))
    b = np.flatnonzero((y==0)&np.isfinite(z))
    eligible = np.ones((len(a),len(b)),bool)
    if matched:
        eligible = abs(age[a,None]-age[None,b])<=3
    twice = ((z[a,None]>z[None,b]).astype('i')*2+(z[a,None]==z[None,b]))*eligible
    def total(grid):
        return (csr_matrix(grid,dtype=np.int32).dot(w[b])*w[a]).sum(axis=0,dtype=np.int64)
    denom = total(eligible)
    meta = dict(pairs=int(denom[0]),ties=int((twice==1).sum()),
                ad_with_partner=int(eligible.any(1).sum()),cn_with_partner=int(eligible.any(0).sum()))
    return quotient(total(twice),2*denom),meta


def endpoint(k,n,limits):
    lo,hi = limits
    require(0<=lo<=hi<=1 and 0<=k<=n and n>0, 'Invalid class limits')
    if k:
        equal(float(binom.sf(k-1,n,lo)),.025)
    else:
        equal(lo,0.)
    if k<n:
        equal(float(binom.cdf(k,n,hi)),.025)
    else:
        equal(hi,1.)


def quantile(sorted_values,percent):
    index,remainder = divmod((len(sorted_values)-1)*percent,1000)
    if not remainder:
        return sorted_values[index]
    return ((1000-remainder)*sorted_values[index]+remainder*sorted_values[index+1])/1000


def summary(v,result):
    """Check number of usable draws, degeneracy, point and both percentile endpoints."""
    require(not np.isinf(v).any(), 'Infinite resampling result')
    r = np.sort(v[1:][np.isfinite(v[1:])])
    require(set(result)=={'estimate','ci','valid','total','constant'} and
            (result['total'],result['valid'],result['constant'])==
            (len(v)-1,len(r),bool(len(r) and r[-1]-r[0]<1e-12)), 'Resampling audit failed')
    point = float(v[0]) if math.isfinite(v[0]) else None
    equal(result['estimate'],point)
    if point is not None and len(r)>1:
        require(len(result['ci'])==2, 'Missing interval')
        for level,bound in zip((25,975),result['ci'],strict=True):
            equal(quantile(r,level),bound)
    else:
        require(result['ci'] is None, 'Unidentified interval')

def decision(y,w,p,threshold,detail):
    if threshold is None:
        require(detail is None, 'Decision invented for missing cutoff')
        return {name:np.full(w.shape[1],np.nan) for name in FIELDS}
    require(detail is not None and detail['threshold']==threshold, 'Wrong operating point')
    rise = p>=threshold
    fall = p<threshold
    def count(selection):
        return w[selection].sum(axis=0,dtype=np.int64)
    a,b = y==1,y==0
    tp,fn = count(a&rise),count(a&fall)
    fp,tn = count(b&rise),count(b&fall)
    ad,cn = int(a.sum()),int(b.sum())
    scored = tp+tn+fp+fn
    cell = dict(n=len(y),ad=ad,cn=cn,tp=tp[0],tn=tn[0],fp=fp[0],fn=fn[0],
                scored=scored[0],correct=tp[0]+tn[0],failed=len(y)-scored[0],
                ad_failures=ad-tp[0]-fn[0],cn_failures=cn-tn[0]-fp[0],
                positive=tp[0]+fp[0],negative=tn[0]+fn[0])
    require(all(detail[k]==v for k,v in cell.items()), 'Confusion table mismatch')
    require(detail['collapsed']==bool(not (rise.any() and fall.any())), 'Incorrect collapse flag')
    for field,hit,key in [('ppv',tp[0],'positive'),('npv',tn[0],'negative')]:
        equal(detail[field],float(hit/cell[key]) if cell[key] else None)
    endpoint(int(tp[0]),ad,detail['sensitivity_ci'])
    endpoint(int(tn[0]),cn,detail['specificity_ci'])
    parts = dict(sensitivity=tp/ad,specificity=tn/cn,
                 balanced_accuracy=(tp/ad+tn/cn)/2,accuracy=(tp+tn)/len(y),
                 accepted_balanced_accuracy=(quotient(tp,tp+fn)+quotient(tn,tn+fp))/2,
                 call_fraction=quotient(tp+fp,scored))
    for k in set(FIELDS)-{'call_fraction'}:
        equal(parts[k][0] if math.isfinite(parts[k][0]) else None,detail[k])
    return parts


def precision(y,z):
    pos = z[y==1]
    if not len(pos) or len(pos)==len(z):
        return None
    return math.fsum(int((pos>=s).sum())/int((z>=s).sum()) for s in pos)/len(pos)


def metrics(y,age,w,z,p,spec,detail):
    ok = np.isfinite(p)
    have = np.isfinite(z)
    require(not np.isinf(z).any() and not np.isinf(p).any() and not (ok&~have).any() and
            detail['n']==len(z)==len(p)==len(y)==len(age) and
            detail['raw_scored']==int(have.sum()) and detail['calibrated']==int(ok.sum()),
            'Incorrect model coverage')
    equal(detail['scores']['average_precision'],precision(y[have],z[have]))
    raw_n = w[have].sum(0)
    p_n = w[ok].sum(0)
    error = ((y[ok]-p[ok])**2)[:,None]*w[ok]
    output = dict(coverage=raw_n/len(y),calibrated_coverage=p_n/len(y),
                  brier=quotient(error.sum(0),p_n))
    for key,matched,label in [('auroc',False,'all_pairs'),('age_rank',True,'matched')]:
        output[key],meta = ranks(y,age,z,w,matched)
        require(meta==detail[label], 'Pair metadata disagrees')
    for key in RULES:
        prefix = '' if key=='threshold' else key+'_rule_'
        v,t = (expit(z),.5) if key=='zero' else (p,spec[key])
        out = decision(y,w,v,t,detail[key])
        output.update({prefix+k:u for k,u in out.items()})
    return output


def check_table(data,comparison):
    require(set(data)==set(comparison['models']), 'Different reported models')
    expected = {p for p in DIFFS if set(p.split('-'))<=set(data)}
    require(set(comparison['contrasts'])==expected, 'Different comparisons')
    n = 0
    for k in list(data)+sorted(expected):
        if k in data:
            values = data[k]
            table = comparison['models'][k]
        else:
            a,b = k.split('-')
            values = {s:arr-data[b][s] for s,arr in data[a].items()}
            table = comparison['contrasts'][k]
        require(set(values)==set(table), 'Metric list changed')
        for field,series in values.items():
            summary(series,table[field])
            n += 1
    return n


def table(inputs,label,comp,reps):
    require(set(comp)==set(GROUPS)|{'overall','brainlat'}, 'Group report changed')
    cache = {}
    total = 0
    for j,g in enumerate(GROUPS):
        entry = comp[g]
        x = inputs[g]
        index = np.ones(len(x['y']),bool)
        if label=='ages60to85':
            index = (x['age']>=60)&(x['age']<=85)
        y,age = x['y'][index],x['age'][index]
        require((entry['people'],entry['ad'],entry['cn'])==(len(y),int(y.sum()),int((y==0).sum()))
                and set(entry['detail'])==set(x['models']), 'Incorrect subgroup denominator')
        w = weights(y,85791+j,reps)
        cache[g] = {k:metrics(y,age,w,z[index],p[index],spec,entry['detail'][k])
                    for k,(z,p,spec) in x['models'].items()}
        total += check_table(cache[g],entry)
    for name,groups in (('overall',GROUPS),('brainlat',GROUPS[1:])):
        base = cache[groups[0]]
        means = {k:{s:sum(cache[g][k][s] for g in groups)/len(groups)
                    for s in base[k]} for k in base}
        total += check_table(means,comp[name])
    return total


def primary(record):
    summary_table = record['results']
    target = {}
    for k in ('E','R'):
        ci = summary_table['overall']['contrasts']['V-'+k]['balanced_accuracy']
        target['improves_'+k] = bool(ci['ci'] and ci['ci'][0]>0 and ci['valid']==ci['total'])
    scored = [summary_table[g]['detail'] for g in GROUPS]
    operating_points = [s['V']['threshold'] for s in scored]
    target['no_collapse'] = all(v is not None and not v['collapsed'] for v in operating_points)
    target['no_coverage_loss'] = all(v['V']['raw_scored']>=v[q]['raw_scored']
                                     for q in ('E','R') for v in scored)
    target['priority'] = all(target.values())
    target['class_targets'] = all(v is not None and v[k]>=.85 and v[k+'_ci'][0]>=.80
                                    for v in operating_points for k in ('sensitivity','specificity'))
    target['external_validation'] = False
    require(record['priority']==target, 'Model promotion status changed')


def benchmark(root,rows):
    """Replay the application reference only on the two extra development groups."""
    folder = root/'run'
    proof = freeze.verify_lock(root/'tensors',folder)
    require(digest(folder/'lock.json')==(root/'selection.sha256').read_text().strip() and
            proof['candidate']=='E','Different reference ensemble')
    model = inference.Ensemble.load(folder/'frozen/E.pt',proof['arms']['E']['sha256'])
    ref = dict(slope=model.slope,offset=model.offset,threshold=model.threshold,balanced=None)
    raw = {}
    with torch.inference_mode():
        for r in rows:
            if r['origin']['center']=='Besga' or not r['accepted']:
                continue
            tensor = torch.from_numpy(center_train.tensor(root,r))[None]
            raw[r['i']] = [float(net(tensor).item()) for net in model.models]
    return ref,raw


def reconstruct(rows,raw,recipes,pilot):
    inputs = {}
    ref,benchmark_raw = pilot
    expected = {r['i'] for r in rows if r['accepted'] and r['origin']['center'] in GROUPS[1:]}
    require(set(benchmark_raw)==expected, 'Application assessment population changed')
    for g,bit in BITS.items():
        key = str(7-bit)
        ids = [r['i'] for r in rows if r['origin']['center']==g]
        model = {}
        for k in KINDS+(('P1',) if bit!=1 else ()):
            params = ref if k=='P1' else recipes[key]['models'][k]
            values = [benchmark_raw.get(i) if k=='P1' else raw[i][key].get(k) for i in ids]
            z,p = np.asarray([scores(v,params) for v in values],float).T
            model[k] = z,p,params
        inputs[g] = dict(y=np.asarray([rows[i]['origin']['y'] for i in ids]),
                         age=np.asarray([rows[i]['origin']['age'] for i in ids],float),models=model)
    return inputs


def concordance(y,z):
    cases = z[(y==1)&np.isfinite(z)]
    controls = z[(y==0)&np.isfinite(z)]
    if len(cases)*len(controls)==0:
        return None
    return sum(int(x>=v)+int(x>v) for x in cases for v in controls)/(2*len(cases)*len(controls))


def secondary(rows,raw,inputs,record):
    """Review disclosure gates before subgroup interpretation and check seed spread."""
    verified = strata = blocked = constant = 0
    require(set(record['groups'])==set(GROUPS), 'Group count changed')
    for g,bit in BITS.items():
        ids = [r['i'] for r in rows if r['origin']['center']==g]
        y = inputs[g]['y']
        models = inputs[g]['models']
        report = record['groups'][g]
        allowed = ['age','sex','field','vendor','original_code']
        require(set(report['strata'])==set(allowed) and set(report['seeds'])==set(NEURAL),
                'Demographic or seed fields changed')
        for name in allowed:
            entry = report['strata'][name]
            values = [rows[i]['origin'].get(name) for i in ids]
            if name=='age':
                values = ['under_75' if age<75 else '75_or_older' for age in values]
            levels = np.asarray([str(v or 'unknown') for v in values])
            labels = set(levels)
            if len(labels)==1:
                require(entry=={'unavailable':True}, 'Single-level field marked assessable')
                constant += 1
                continue
            if min(int(((y==a)&(levels==v)).sum()) for a in (0,1) for v in labels)<5:
                require(entry=={'suppressed':True}, 'Sparse class not suppressed')
                blocked += 1
                continue
            require(set(entry)=={'groups'} and set(entry['groups'])==labels, 'Missing stratum')
            for v in labels:
                flag = levels==v
                stratum = entry['groups'][v]
                n = int(flag.sum())
                require(set(stratum)==set(models), 'Missing subgroup model')
                for k,(z,p,params) in models.items():
                    part = stratum[k]
                    require(part['n']==n, 'Subgroup size changed')
                    equal(part['auroc'],concordance(y[flag],z[flag]))
                    equal(part['coverage'],int(np.isfinite(z[flag]).sum())/n)
                    t = params['threshold']
                    if t is None:
                        require(part['clinical'] is None, 'Invented stratum cutoff')
                    else:
                        hit = ((p[flag]>=t)&(y[flag]==1))|((p[flag]<t)&(y[flag]==0))
                        data = part['clinical']
                        require(data['n']==n and data['correct']==int(hit.sum()) and
                                data['scored']==int(np.isfinite(p[flag]).sum()), 'Stratum calls changed')
                        for a,metric in enumerate(('specificity','sensitivity')):
                            cls = y[flag]==a
                            equal(data[metric],int(hit[cls].sum())/int(cls.sum()))
                strata += 1
        ok = [i for i in ids if rows[i]['accepted']]
        outcome = np.asarray([rows[i]['origin']['y'] for i in ok])
        for k in NEURAL:
            seeded = report['seeds'][k]
            require(seeded['n']==len(ok) and len(seeded['auroc'])==3, 'Wrong seed summary')
            values = np.array([raw[i][str(7-bit)][k] for i in ok])
            for v,s in zip(values.T,seeded['auroc'],strict=True):
                equal(concordance(outcome,v),s)
            # For three values, population SD is one third of the norm of pair differences.
            sd = [math.hypot(a-b,b-c,a-c)/3 for a,b,c in values]
            equal(math.fsum(sd)/len(ok),seeded['mean_sd'])
            params = models[k][2]
            agreement = None
            if params['threshold'] is not None:
                calls = expit(params['slope']*values+params['offset'])>=params['threshold']
                agreement = sum(len(set(v))==1 for v in calls)/len(ok)
            equal(agreement,seeded['agreement'])
            verified += 3
    return dict(seed_rankings=verified,levels=strata,suppressed=blocked,single_level=constant)


def audit(rows,raw,recipes,pilot,record,reps):
    fit = calibration(rows,raw,recipes)
    inputs = reconstruct(rows,raw,recipes,pilot)
    n = table(inputs,'results',record['results'],reps)
    limited = all(set(x['y'][(x['age']>=60)&(x['age']<=85)])=={0,1} for x in inputs.values())
    require(limited==(record['ages60to85'] is not None), 'Restricted table availability')
    if limited:
        n += table(inputs,'ages60to85',record['ages60to85'],reps)
    primary(record)
    return dict(records=len(rows),bootstrap_draws=reps,verified_summaries=n,
                calibration=fit,restricted=limited,benchmark_scores=len(pilot[1]),
                secondary=secondary(rows,raw,inputs,record))


def run(root):
    torch.set_num_threads(2)
    folder = root/'center-training'
    ref,_,rows,raw = center_lock.verify(root,folder)
    source = folder/'results/clinical.json'
    record = read(source)
    require(record['method']==dict(lock=digest(folder/'lock.json'),pilot=digest(root/'run/lock.json'),
            code=digest(Path(center_report.__file__)),statistics=digest(Path(center_statistics.__file__)),
            repeats=10000),'Unverified study report')
    result = audit(rows,raw,ref['calibrations'],benchmark(root,rows),record,10000)
    stamp = dict(source=digest(source),method=record['method'],code=digest(Path(__file__)),**result)
    dest = folder/'results/recheck.json'
    require(not dest.is_symlink(), 'Unexpected audit destination')
    if not dest.exists():
        write_json(dest,stamp)
    require(read(dest)==stamp,'Earlier audit changed')
    print('Rebuilt',result['verified_summaries'],'estimates and intervals from group-excluded outputs.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root)
