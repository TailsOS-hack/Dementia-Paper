"""WHV-U1. Dependence of held-out calls on the calibration sample alone."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import binom

from cortex import networks
from cortex.study import fit,freeze,paired_fit as base,paired_seal as seal,norm_seal,norm_fit
from cortex.study.cache import private,write_json
from cortex.study.prepare import digest,require
from cortex.study.overlap import read

ARMS = {**{k:'p2' for k in 'ABCDENF'},**{k:'g1' for k in 'GH'},**{k:'i1' for k in 'IJ'}}


def illustration(n):
    """An order statistic for a fixed function with i.i.d. continuous positive scores."""
    require(type(n) is int and n>0,'Positive calibration sample required')
    rank = n-(9*n+9)//10+1
    return dict(n=n,rank=rank,expected_sensitivity=1.-rank/(n+1),
                probability_at_least_target=float(binom.sf(rank-1,n,.10)))


def apply(y,inner,outer):
    require(y.shape==inner.shape and inner.ndim==outer.ndim==1 and len(outer)>0 and
            np.isfinite(inner).all() and np.isfinite(outer).all() and set(y)=={0,1},
            'Invalid inner or outer inputs')
    cal,p = seal.calibrate(y,inner)
    cut = cal['threshold']
    rank = illustration(int(y.sum()))['rank']
    raw_cut = np.sort(inner[y==1])[rank-1]
    require(cal['slope']>0 and np.sort(p[y==1])[rank-1]==cut and
            (p>=cut)[y==1].mean()>=.9,'Ordered score does not reproduce threshold')
    prob = expit(cal['slope']*outer+cal['offset'])
    info = dict(rank=rank,raw_cut=float(raw_cut),ad=int(y.sum()),cn=int(len(y)-y.sum()),
                above=int((prob>=cut).sum()),tied=int((prob==cut).sum()),
                raw_disagreements=int(((prob>=cut)!=(outer>=raw_cut)).sum()))
    return cal,prob,prob-cut,info


def delete(y,inner,outer):
    """No held-out diagnoses enter this step. Keep all neural predictions fixed."""
    cal,p,d,info = apply(y,inner,outer)
    require(min(int((y==g).sum()) for g in (0,1))>=2,'Insufficient calibration observations')
    p_after = np.empty((len(y),len(outer)))
    margins = np.empty_like(p_after)
    mismatches,ties = np.empty(len(y),int),np.empty(len(y),int)
    for i in range(len(y)):
        _,pp,dd,item = apply(np.delete(y,i),np.delete(inner,i),outer)
        p_after[i],margins[i] = pp,dd
        mismatches[i],ties[i] = item['raw_disagreements'],item['tied']
    require(np.isfinite(margins).all() and np.isfinite(p_after).all(),'Missing deletion result')
    flip = (margins>=0)!=(d>=0)[None,:]
    info.update(calibration=cal,calibration_n=len(y),evaluation_n=len(p))
    return dict(fold=info,prob=p,margin=d,deleted=y,changed=flip,
                to_positive=flip&(margins>=0),to_negative=flip&(margins<0),
                clear_both=flip&(np.abs(margins)>1e-6)&(np.abs(d)[None,:]>1e-6),
                change=np.abs(p_after-p[None,:]),ties=ties,raw_disagreements=mismatches)


def totals(folds,group):
    total = dict(evaluations=0,changed=0,people_ever_changed=0,to_positive=0,
                 to_negative=0,clear_both=0,largest_score_change=0.,
                 ties=0,raw_disagreements=0)
    for item in folds:
        mask = np.ones(len(item['deleted']),bool) if group is None else item['deleted']==group
        changed = item['changed'][mask]
        total['evaluations'] += int(changed.size)
        total['people_ever_changed'] += int(changed.any(axis=0).sum())
        for key in ('changed','to_positive','to_negative','clear_both','ties','raw_disagreements'):
            total[key] += int(item[key][mask].sum())
        total['largest_score_change'] = max(total['largest_score_change'],float(item['change'][mask].max()))
    require(total['changed']==total['to_positive']+total['to_negative'],'Lost transition')
    return total


def evaluate(y,roles,outer,pairs,original):
    require(y.shape==roles.shape==outer.shape==(32,) and set(y)=={0,1} and
            set(roles)==set(range(4)) and set(pairs)==set(base.PAIRS),'Unexpected dimensions')
    replay = seal.nested(y,roles,outer,pairs)
    require(all(original[k]==v for k,v in replay.items()),'Nested calculation changed')
    prob = np.array(original['probability'])
    t = np.array(original['thresholds'])
    folds = []
    for k in range(4):
        use = roles!=k
        require(int(use.sum())==24,'Wrong fold size')
        inner = np.full(len(y),np.nan)
        for j in sorted(set(roles[use])):
            source = pairs[tuple(sorted((j,k)))]
            inner[roles==j] = source[roles==j]
        require(np.array_equal(np.isfinite(inner),use),'Calibration overlap')
        result = delete(y[use],inner[use],outer[~use])
        cal = result['fold']['calibration']
        require(cal==original['folds'][str(k)]['calibration'] and
                np.array_equal(result['prob'],prob[~use]) and np.all(t[~use]==cal['threshold']) and
                np.array_equal(result['margin']>=0,prob[~use]>=t[~use]),'Mismatched original predictions')
        result['fold'].update(evaluation_ad=int(y[~use].sum()),evaluation_cn=int((y[~use]==0).sum()))
        folds.append(result)
    stats = {name:totals(folds,g) for name,g in (('all',None),('AD',1),('CN',0))}
    require(stats['all']['evaluations']==32*24 and
            stats['AD']['evaluations']+stats['CN']['evaluations']==32*24,'Unpaired calculations')
    loss = (prob-y)**2
    return dict(n=len(y),folds=[f['fold'] for f in folds],deletions=stats,
                observed_minus_predicted=float(y.mean()-prob.mean()),
                brier=float(loss.mean()),
                equal_class_brier=float(.5*sum(loss[y==g].mean() for g in (0,1))))


def additional(root,arm,y,roles,lock):
    """Assemble the saved predictions for all omitted pairs and original folds."""
    method = ARMS[arm]
    original,records = norm_seal.results(root,arm,y,roles)
    require(original==lock['models'][arm] and records==lock['fits'][arm],'Model proof changed')
    outer = np.full((len(y),3),np.nan)
    pairs = {pair:np.full_like(outer,np.nan) for pair in base.PAIRS}
    for omitted in norm_fit.SPLITS:
        if not omitted:
            continue
        locations = np.flatnonzero(np.isin(roles,omitted))
        a = outer if len(omitted)==1 else pairs[omitted]
        for j,seed in enumerate(networks.SEEDS):
            name = base.name(omitted,seed)
            data = read(root/method/arm/(name+'.json'))
            require(np.array_equal(locations,data['excluded_ids']) and
                    np.isnan(a[locations,j]).all(),'Incorrect held-out set')
            a[locations,j] = data['excluded_logits']
    return outer.mean(1),{k:v.mean(1) for k,v in pairs.items()}


def locked(root):
    result = {'p2':seal.verify(root,root/'p2')}
    for key in ('i1','g1'):
        result[key],paired = norm_seal.verify(root,key)
        require(paired==result['p2'],'Different parent lock')
    for k in result:
        require((root/(k+'-selection.sha256')).read_text().strip()==digest(root/k/'lock.json'),
                'Mismatch with archived receipt')
    return result


def run(root):
    out = root/'cutoff-sensitivity'
    private(out)
    proof = freeze.verify_lock(root/'tensors',root/'run')
    locks = locked(root)
    y = np.array([r['y'] for r in fit.manifest(root/'tensors') if r['split']=='train'])
    roles = fit.split_folds(y)
    require(all(lock['roles']==roles.tolist() for lock in locks.values()),'Different participants')
    cases = {}
    for arm,key in ARMS.items():
        lock = locks[key]
        if key=='p2':
            outer,pairs,records = seal.results(root,root/key,arm,roles,proof)
            require(records==lock['fits'][arm],'Wrong held-out record')
        else:
            outer,pairs = additional(root,arm,y,roles,lock)
        cases[arm] = evaluate(y,roles,outer,pairs,lock['models'][arm])
        print('Verified calibration and all single-record deletions for',arm,flush=True)
    sizes = sorted({int(y.sum())}|{row['ad'] for row in cases['E']['folds']})
    examples = [illustration(n) for n in sizes]
    require(locks==locked(root),'Lock changed')
    write_json(out/'summary.json',dict(study='WHV-U1',summary=cases,illustrations=examples,
               plan=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/threshold-audit.md'),
               inputs={k:digest(root/k/'lock.json') for k in locks},method=digest(Path(__file__))))
    print('Threshold audit complete. No original results changed.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
