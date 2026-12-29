"""WHV-T1 fixed stress, age and advancement checks. No choices based on validation."""
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np

from cortex.study import (transfer_challenge as tests,transfer_fit as heads,transfer_eval as audit,
                          norm_stats as stats,paired_report,fit)
from cortex.study.cache import private,write_json
from cortex.study.prepare import digest,require
from cortex.study.overlap import read


def paired(y,clean,stress,cutoff,reps=10000):
    """One held-out or reused refit prediction per condition and person."""
    require(len(y)==len(clean)==len(cutoff),'Missing clean prediction')
    cases = []
    positions = {(v['origin']['i'],v['origin']['condition']):v for v in stress}
    require(len(positions)==len(stress),'Duplicate perturbation')
    cuts = {'E':list(cutoff),**{k:[v['thresholds'][k] for v in clean] for k in heads.ARMS}}
    for e in clean:
        entry = {'clean':e['scores']}
        for label in paired_report.LEVELS[1:]:
            record = positions[e['i'],label]
            require(e['role']==record['origin']['role'],'Different held-out model')
            entry[label] = record.get('scores',{})
        cases.append(entry)
    return stats.clinical(y,cases,cuts,reps,contrasts=audit.CONTRASTS)


def technical(rows,cutoffs,reps=10000,seed=416701):
    """Paired transfer correlations, using the same conventions as the age analysis."""
    ids = [r['origin']['i'] for r in rows]
    require(len(set(ids))==len(rows) and set(cutoffs)==set(audit.ARMS),'Different participant sets')
    eligible = [r for r in rows if r['accepted']]
    n = len(eligible)
    out = dict(acquired=len(rows),accepted=n,failed=len(rows)-n,models={},differences={},estimable=False)
    if n<2:
        return out
    age = np.array([r['origin']['age'] for r in eligible],dtype='d')
    require(np.min(age)>=18 and np.isfinite(age).all(),'Age not verified')
    indices = np.vstack([np.arange(n),np.random.default_rng(seed).integers(0,n,(reps,n))])
    ranks,values = {},{}
    for k in audit.ARMS:
        scores = np.array([r['scores'][k] for r in eligible],dtype='d')
        rho,slope = np.hstack([np.array(stats.estimate_rows(age[ix],scores[ix]))
                               for ix in np.array_split(indices,(reps//512)+1)])
        values[k],ranks[k] = scores,rho
        out['models'][k] = dict(spearman=stats.intervals(rho),slope_decade=stats.intervals(slope),
                minimum=float(scores.min()),maximum=float(scores.max()),mean=float(scores.mean()),
                sd=float(scores.std(ddof=1)),above=int((scores>=cutoffs[k]).sum()))
    for a,b in audit.CONTRASTS:
        change = np.abs(ranks[a])-np.abs(ranks[b])
        shift = values[a]-values[b]
        out['differences'][a+'_'+b] = dict(absolute_age=stats.intervals(change),
                                             signed_score=stats.intervals(shift[indices].mean(1)))
    effect = out['differences']['K_E']['absolute_age']
    out['estimable'] = bool(n>=30 and effect['ci'] is not None and
                            effect['valid_resamples']>=.95*reps and min(np.ptp(values[k]) for k in ('K','E'))>0)
    return out


def decision(results,age):
    """Future research only. No changes to the released pilot predictor."""
    k,e = (results['arms'][a] for a in ('K','E'))
    trained = results['differences']['K_K0']['clean_balanced']
    drift = results['differences']['K_E']['absolute']
    criteria = dict(
        positive_lower_bound=bool(trained['ci'] is not None and trained['ci'][0]>0),
        predicts_both=all(not m['collapsed'] for m in k['views'].values()),
        clean=k['views']['clean']['balanced_accuracy']>=e['views']['clean']['balanced_accuracy'],
        stressed=k['average']['balanced']['mean']>=e['average']['balanced']['mean'],
        coverage=all(k['views'][j]['scored']>=e['views'][j]['scored'] for j in paired_report.LEVELS),
        drift=bool(drift['mean'] is not None and drift['mean']<=0),
        age=bool(age['estimable'] and age['differences']['K_E']['absolute_age']['estimate']<=0))
    return dict(criteria=criteria,further_testing=all(criteria.values()))


def check_clean(root,group,model,rows):
    original = read(root/'p2/results/records.json')[group]
    order = [(i,r) for i,r in enumerate(fit.manifest(root/'tensors')) if r['split']==group]
    y,clean = [],[]
    for j,((i,r),a,b) in enumerate(zip(order,rows,original['people'],strict=True)):
        require(a['i']==b['i']==i and a['role']==b['role']==(model['roles'][j] if group=='train' else -1),
                'Unpaired clean inputs')
        y.append(r['y'])
        clean.append(dict(**{k:a[k] for k in ('i','role','thresholds')},
                          scores={**a['scores'],'E':b['clean']['E']}))
    return np.array(y),clean,original['thresholds']['E']


def run(root):
    model = heads.verify(root)
    out = root/'transfer/results'
    private(out)
    record = read(out/'clean.json')
    require(record['lock']==digest(root/'transfer/lock.json') and
            record['records']==digest(out/'clean-records.json') and
            record['validation']==digest(out.parent/'val/index.json') and
            record['method']==digest(Path(audit.__file__)),'Wrong original inputs')
    clean = read(out/'clean-records.json')
    rows = {k:tests.process(root,k) for k in tests.SAMPLES}
    summary = {}
    for group in ('train','val'):
        y,data,t = check_clean(root,group,model,clean[group])
        result = paired(y,data,rows['stress'],t)
        for arm in audit.ARMS:
            prior = record['summary'][group]['models'][arm]
            now = result['arms'][arm]['views']['clean']
            require(all(now[k]==prior[k] for k in ('tp','tn','fp','fn','correct','coverage')),
                    'Original clean decisions changed')
        summary[group] = result
    cutoff = {k:heads.select(model,k,-1)[1]['threshold'] for k in heads.ARMS}
    cutoff['E'] = read(root/'run/lock.json')['arms']['E']['calibration']['threshold']
    groups = dict(temple=rows['temple'],hongkong=rows['hongkong'],
                  older=[v for v in rows['temple'] if v['origin']['age']>=40])
    require(len(groups['older'])==53,'Age sample changed')
    summary['technical'] = {k:technical(v,cutoff) for k,v in groups.items()}
    summary['decision'] = decision(summary['train'],summary['technical']['older'])
    summary['support'] = {}
    for k,r in rows.items():
        ok = [a for a in r if a['accepted']]
        summary['support'][k] = dict(acquired=len(r),scored=len(ok),
             planes={i:sum(a['coverage'][i] for a in ok) for i in ('acquired','brain','covered')},
             max_error=max((a['original_error'] for a in ok),default=None),
             mass_error=max((a['mass_error'] for a in ok),default=None))
    require(model==heads.verify(root),'Transfer lock changed')
    write_json(out/'summary.json',dict(study='WHV-T1',summary=summary,lock=record['lock'],
               clean=digest(out/'clean.json'),method=digest(Path(__file__)),
               challenges={k:digest(out.parent/k/'index.json') for k in tests.SAMPLES}))
    print('Transfer challenge complete. This is not a clinical release.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
