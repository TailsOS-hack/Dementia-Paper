"""Synthetic rehearsal of the amended paired study, without images or patient files.

Run with no arguments. No input reader, network, database, fitting of imaging
models or authority to run a clinical comparison. All numbers are invented.
"""
from __future__ import annotations
import hashlib
import json
import sys
from collections import Counter
from statistics import mean

from research.dementia_round3 import calibration as reserved,statistics as paired
from cortex.study import qualification as intake
from cortex.study.validation_metrics import (counts,describe,mci,require,valid_score)

PREFIX='DEMO-'
AXES=('age_band','sex','education','reported_group','scanner','field_strength','protocol','quality')
ARMS=('old','new')  # A and B in this simulation only


def digest(text):
    return hashlib.sha256((PREFIX+text).encode()).hexdigest()


def sample():
    """Two small development sources and two unequal external sources.

    Each site has n per binary group and six MCI examples. Development scores
    represent a separate reserved calibration partition. No training subjects
    enter this demonstration. The invented site contrast is set by construction.
    """
    scans,visits,output=[],[],[]
    for name,role,n in [('a','development',20),('b','development',20),
                        ('large','external',100),('small','external',20)]:
        site=PREFIX+name
        for category,(state,cause) in enumerate([('normal','none'),('dementia','AD'),('MCI','other')]):
            for i in range(6 if category==2 else n):
                person=f'{site}-{category}-{i:03}'
                key=person+'-index'
                row=dict(person=person,site=site,institution=site,source=site,
                         series=key,role=role,day=0,blind_quality=2,complete_t1=True,
                         structural_3d=True,pixel_digest=digest(key),local_key=person,
                         linkage_verified=True,permission_verified=True,
                         age=None if i%11==0 else 59+(i%24),sex=('X','Y')[i%2],
                         education=('a','b','unknown')[i%3],reported_group=('R','S')[i%2],
                         scanner=('M','N')[i%2],field_strength=('1.5T','3T')[i%2],
                         protocol=('P','Q')[i%2],quality='review' if i%4==0 else 'standard')
                scans.append(row)
                visits.append(dict(person=person,day=120 if i%5==0 else -14,
                                   cognitive_status=state,etiology=cause,mci_defined=category==2,
                                   verified_reference=True))
                if i==0:
                    # A later complete scan and a closer assessment must not replace this index.
                    extra=person+'-later'
                    scans.append(dict(row,day=400,series=extra,pixel_digest=digest(extra)))
                    visits.append(dict(person=person,day=400,cognitive_status='dementia',
                                       etiology='AD',mci_defined=False,verified_reference=True))
                result={k:row[k] for k in ('person','series','site','institution','source','role')}
                for arm in ARMS:
                    status='ok'
                    share=None
                    if category==2:
                        score=.25+.10*i+(.03 if arm=='new' else 0.)
                        if i==(2 if arm=='new' else 4):
                            status='failed' if arm=='new' else 'abstain'
                        elif i!=0:
                            share=.03*i
                    elif role=='development':
                        # Overlap prevents complete separation of calibration scores.
                        score=(.30+.025*i if category else .10+.025*i)
                        if i in (3,15):score+=.01 if arm=='new' else 0.
                    else:
                        correct={'large':{'old':70,'new':90},'small':{'old':18,'new':10}}
                        hit=i<correct[name][arm]
                        score=.8 if hit==bool(category) else .18
                        if name=='small' and arm=='new' and 10<=i<18:
                            status='failed' if i%2 else 'abstain'
                    result.update({arm+'_status':status,arm+'_score':score if status=='ok' else None,
                                   arm+'_ad_share':share})
                output.append(result)
    return scans,visits,output


def roster(scans,visits):
    """The hash inputs are explicit simulation markers, never real review receipts."""
    require(scans and all(str(s[k]).startswith(PREFIX)
            for s in scans for k in ['person','series','site','institution','source','local_key']),
            'Only simulated data are supported')
    aliases={s['source']:s['source'] for s in scans}
    check=intake.preflight(scans,visits,blocked_people=set(),blocked_pixels=set(),aliases=aliases,
                           reviews={k:digest('simulated-'+k) for k in intake.REVIEWS})
    require(not check['authorized_to_train'] and not check['external_release_allowed'],
            'Rehearsal cannot authorize a study')
    require(check['minimum_institutions'] and not any(check['incomplete_site_strata'].values()),
            'Institution or diagnostic stratum unavailable')
    require(not check['excluded'] and check['unique_people']==len(check['primary_private']),
            'Unreconciled fictional index series')
    lookup={(s['person'],s['series']):s for s in scans}
    rows=[]
    for r in check['primary_private']:
        s=lookup[r['person'],r['series']]
        require(r['series']==r['person']+'-index','Unexpected index series')
        fields={k:s.get(k) for k in AXES if k!='age_band'}
        age=s.get('age')
        require(age is None or type(age) in (float,int) and 0<=age<=120,'Invalid age')
        fields['age_band']='missing' if age is None else ('under75' if age<75 else '75plus')
        fields={k:'missing' if v in (None,'','unknown','not_reported') else v for k,v in fields.items()}
        require(all(type(v) is str for v in fields.values()),'Use fixed source categories')
        rows.append({**r,**fields})
    return rows

def link(selected,outputs):
    """Join exactly once. Outcomes and scores must reference the same index."""
    by_person={r['person']:r for r in outputs}
    require(len(by_person)==len(outputs)==len(selected) and
            set(by_person)=={r['person'] for r in selected},'Missing, extra or duplicate result')
    rows=[]
    identity={'person','series','site','institution','source','role'}
    values={a+'_'+k for a in ARMS for k in ('status','score','ad_share')}
    for chosen in sorted(selected,key=lambda s:s['person']):
        pred=by_person[chosen['person']]
        require(set(pred)==identity|values and all(pred[k]==chosen[k] for k in identity),
                'Prediction identity changed or reference leaked into the prediction')
        for a in ARMS:
            p,status,q=(pred[a+'_'+k] for k in ('score','status','ad_share'))
            require(status in ('ok','abstain','failed') and
                    (valid_score(p) if status=='ok' else p is None),'Invalid score or failure')
            require(q is None or (chosen['group']=='MCI' and status=='ok' and valid_score(q)),
                    'Unexpected map statistic')
        sample=dict(**chosen,patient_id=chosen['person'],site_id=chosen['site'],
                    partition='calibration' if chosen['role']=='development' else 'external')
        sample.update({k:pred[k] for k in values})
        if chosen['group']!='MCI':
            require(chosen['group'] in ('CN','AD'),'Unknown reference')
            sample['diagnosis']=int(chosen['group']=='AD')
        rows.append(sample)
    return rows


def fit_development(rows):
    """Use the reserved simulated calibration cohort only, no later threshold choice."""
    require(rows and all(r['partition']=='calibration' and r['role']=='development' and
            r['group'] in ('CN','AD') for r in rows),'Invalid calibration membership')
    fits={}
    for a in ARMS:
        fit=reserved.fit_calibration(rows,role='development_calibration',class_order=['CN','AD'],
                                     score_field=a+'_score')
        require(fit.get('threshold_status')=='available' and fit['slope']>0,
                'Missing feasible and increasing calibration')
        fits[a]=fit
    return fits


def calibrate(rows,fits):
    require(rows and all(r['partition']=='external' and r['role']=='external' for r in rows),
            'External simulation only')
    converted=[r.copy() for r in rows]
    for a in ARMS:
        f=fits[a]
        require(f['score_field']==a+'_score' and f['threshold_status']=='available' and
                valid_score(f['threshold']) and f['slope']>0,'Calibration identity mismatch')
        field=a+'_score'
        pred=reserved.apply_calibration([r[field] for r in rows],f)
        for r,value in zip(converted,pred,strict=True):
            r[field]=value
    return converted


def window(rows,thresholds,sites):
    """Keep planned sites visible if the narrower window empties a stratum."""
    require(len(sites)>=2 and all(r['site'] in sites and r['partition']=='external' for r in rows),
            'Unplanned analysis roster')
    require(len({r['person'] for r in rows})==len(rows),'Repeated participant')
    details={}
    binary=[r for r in rows if r['group']!='MCI']
    empty=sparse=False
    for site in sorted(sites):
        b=[r for r in binary if r['site']==site]
        d=Counter(r['diagnosis'] for r in b)
        empty|=min(d[1],d[0])==0
        sparse|=min(d[1],d[0])<10
        aux=[r for r in rows if r['site']==site and r['group']=='MCI']
        splits={}
        for k in AXES:
            groups={}
            for value in sorted({r[k] for r in b}):
                group=[r for r in b if r[k]==value]
                groups[value]={a:counts(group,a,thresholds[a]) for a in ARMS}
            splits[k]=groups
        details[site]=dict(binary=len(b),models={a:describe(b,a,thresholds[a]) for a in ARMS},
                           mci=mci(aux,thresholds),groups=splits)
    require(len(rows)==sum(v['binary']+v['mci']['n'] for v in details.values()),'Incorrect window total')
    if empty:
        return dict(valid=False,empty=True,sparse=True,sites=details,paired=None,pooled=None)
    analysis=paired.analyze(binary,old_threshold=thresholds['old'],new_threshold=thresholds['new'],
                            bootstrap_replicates=10000)
    require(analysis['n_sites']==len(sites) and not analysis['clinical_approval'],'Incorrect paired result')
    # A supplemental check using literal outcome counts for the same denominators.
    deltas=[]
    pooled={}
    for site,v in details.items():
        for a in ARMS:
            c=v['models'][a]['confusion']
            ref=analysis['sites'][site]['models'][a]
            require(c['AD']['correct']['estimate']==ref['sensitivity_ad']['estimate']
                    and c['CN']['correct']['estimate']==ref['specificity_cn']['estimate']
                    and v['models'][a]['coverage']['estimate']==ref['coverage'],'Confusion mismatch')
        for key in ('CN','AD'):
            results=[v['models'][a]['confusion'][key]['correct']['estimate'] for a in ARMS]
            deltas.append(results[1]-results[0])
    require(abs(mean(deltas)-analysis['new_minus_old_delta'])<1e-12,'Site weighting changed')
    for a in ARMS:
        groups=counts(binary,a,thresholds[a])
        pooled[a]=mean(g['correct']['estimate'] for g in groups.values())
    return dict(valid=True,empty=False,sparse=sparse,sites=details,paired=analysis,pooled=pooled)


def run():
    scans,visits,out=sample()
    selected=roster(scans,visits)
    rows=link(selected,out)
    fit=[r for r in rows if r['role']=='development' and r['group']!='MCI']
    test=[r for r in rows if r['role']=='external']
    require(not {r['institution'] for r in fit}&{r['institution'] for r in test},
            'Development overlaps evaluation')
    fits=fit_development(fit)
    converted=calibrate(test,fits)
    t={a:f['threshold'] for a,f in fits.items()}
    sites={r['site'] for r in test}
    full=window(converted,t,sites)
    narrow=window([r for r in converted if r['within_90']],t,sites)
    require(full['valid'] and narrow['valid'],'Invalid planned simulation')
    require(abs(full['paired']['new_minus_old_delta']+.10)<1e-12 and
            abs(full['pooled']['new']-full['pooled']['old']-.10)<1e-12,
            'Expected deliberate reversal in synthetic comparison')
    return dict(synthetic=True,external_results=False,clinical_approval=False,
                evaluation_authorized=False,full=full,narrow=narrow)


if __name__=='__main__':
    if len(sys.argv)>1:
        raise SystemExit('This fictional exercise takes no inputs.')
    demo=run()
    print('Synthetic demonstration only. No clinical data, external results or approval.')
    for k in ('full','narrow'):
        result=demo[k]
        print(k,json.dumps(dict(paired_site_difference=result['paired']['new_minus_old_delta'],
            weighted_by_people=result['pooled']['new']-result['pooled']['old'],
            mci=sum(r['mci']['n'] for r in result['sites'].values()),
            binary=result['paired']['n_eligible']),allow_nan=False))
