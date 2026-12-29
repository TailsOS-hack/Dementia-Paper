"""Additional descriptive development tables. Never fit or deploy a new classifier.

Report training-fold diagnostics separately from the historical 11. Demographic
tables are for confidential review. No individual predictions are written.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from cortex.study import fit,freeze,paired_seal,norm_seal,transfer_fit,statistics
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest


def binomial(h,n):
    require(0<=h<=n and n>0,'Invalid binomial sample')
    it = binomtest(int(h),int(n)).proportion_ci(.95,method='exact')
    return dict(count=int(h),n=int(n),estimate=float(h/n),ci=[float(it.low),float(it.high)])


def rank_pairs(y,p,groups):
    y,p,g = map(np.asarray,(y,p,groups))
    require(y.ndim==1 and y.shape==p.shape==g.shape and np.isfinite(p).all() and set(y)=={0,1}
            and np.issubdtype(g.dtype,np.integer),'Invalid matched scores')
    positive = y==1
    d = p[positive,None]-p[~positive][None,:]
    v = .5*(1.+np.sign(d))
    same = g[positive,None]==g[~positive][None,:]
    require(same.any(),'No comparison uses the same model')
    row = dict(n=int(d.size),within=int(same.sum()),ties=int((d==0).sum()),all=float(v.mean()),
               shared=float(v[same].mean()),different=float(v[~same].mean()) if not same.all() else None)
    groups = []
    for f in np.unique(g):
        use = (g[positive,None]==f)&(g[~positive][None,:]==f)
        require(use.any(),'Both classes needed in each fold')
        groups.append(float(v[use].mean()))
    row.update(fold_mean=float(np.mean(groups)),fold_min=float(min(groups)),fold_max=float(max(groups)))
    return row


def strata(y,p,t,rows):
    """Suppress an entire comparison when any one denominator is under five."""
    age = np.asarray([r['age'] for r in rows],dtype=float)
    code = np.asarray([r['code'] for r in rows])
    require(len(rows)==len(y) and all(r['split']=='train' for r in rows) and
            np.isfinite(age).all() and set(code)=={'1','2'},'Unreviewed or missing field')
    output = {}
    for name,groups in (('age',{'under_75':age<75,'at_least_75':age>=75}),
                        ('code',{'code_1':code=='1','code_2':code=='2'})):
        if any((sel&(y==c)).sum()<5 for sel in groups.values() for c in [0,1]):
            output[name] = dict(suppressed=True)
            continue
        block = {}
        for label,sel in groups.items():
            ok = (p[sel]>=t[sel])==y[sel]
            rates = {metric:binomial(ok[y[sel]==c].sum(),(y[sel]==c).sum())
                     for c,metric in [(1,'sensitivity'),(0,'specificity')]}
            block[label] = dict(n=int(sel.sum()),**rates,
                balanced_accuracy=float(np.mean([r['estimate'] for r in rates.values()])),
                brier=float(np.mean((p[sel]-y[sel])**2)))
        output[name] = block
    return output


def summarize(y,p,t,g,expected,rows=None):
    y,p,t,g = map(np.asarray,(y,p,t,g))
    require(y.ndim==1 and y.size>1 and np.issubdtype(g.dtype,np.integer),'Invalid ratings')
    require(y.shape==p.shape==t.shape==g.shape and np.isfinite(t).all() and np.isfinite(p).all() and
            np.all((t>=0)&(t<=1)&(p>=0)&(p<=1)),'Clean complete scores required')
    require(all(np.ptp(t[g==k])==0 for k in np.unique(g)),'Different cutoffs in a shared fold')
    hit = (p>=t)==y
    rank = rank_pairs(y,p,g)
    n = len(y)
    rates = {metric:binomial(hit[y==c].sum(),(y==c).sum())
             for c,metric in [(1,'sensitivity'),(0,'specificity')]}
    tp,tn = rates['sensitivity']['count'],rates['specificity']['count']
    called = int((p>=t).sum())
    positives = int(y.sum())
    q = [float(np.mean(y[p>=s])) for s in p[y==1]]
    values = dict(ad=positives,cn=n-positives,tp=tp,tn=tn,fp=called-tp,fn=positives-tp,
                  n=n,correct=int(hit.sum()),scored=n,coverage=1.,accuracy=float(hit.mean()),
                  sensitivity=rates['sensitivity']['estimate'],specificity=rates['specificity']['estimate'],
                  auroc=rank['all'],brier=float(np.mean((y-p)**2)),average_precision=float(np.mean(q)))
    values['balanced_accuracy'] = .5*(values['sensitivity']+values['specificity'])
    for key,value in values.items():
        name = 'auprc' if key=='average_precision' and 'auprc' in expected else key
        require(name in expected and abs(expected[name]-value)<1e-9,'Preserved result mismatch at '+key)
    for field,z in rates.items():
        require(np.allclose(z['ci'],expected[field+'_ci'],rtol=0,atol=1e-9),'Different interval')
        values[field+'_ci'] = z['ci']
    values.update(positive_calls=called,negative_calls=n-called,ppv=tp/called if called else None,
                  npv=tn/(n-called) if called<n else None,mean_score=float(p.mean()),
                  mean_label=float(y.mean()),cutoffs=sorted(set(t.tolist())),
                  score_sd=float(p.std(ddof=1)),rank=rank)
    # A diagnostic calibration fit does not update scores. Follow the minimum
    # sample and nonseparation guards used by the original pilot.
    values['calibration_fit'] = statistics.evaluate(y,p,.5)['calibration_fit']
    bins = []
    group = np.minimum((p*5).astype(int),4)
    for j in range(5):
        keep = group==j
        if keep.any():
            bins.append(dict(bin=j,score=float(p[keep].mean()),**binomial(y[keep].sum(),keep.sum())))
    require(sum(a['n'] for a in bins)==n and sum(a['count'] for a in bins)==positives,
            'Reliability denominator changed')
    values['bins'] = bins
    if rows is not None:
        values['strata'] = strata(y,p,t,rows)
    return values


def verify_ledger(root):
    base = freeze.verify_lock(root/'tensors',root/'run')
    p2 = paired_seal.verify(root,root/'p2')
    roster = fit.manifest(root/'tensors')
    roles = np.array(p2['roles'])
    tables = {k:{} for k in ['train','val']}
    initial = read(root/'report/validation.json')
    paired = read(root/'p2/results/summary.json')
    require(initial['lock']==digest(root/'run/lock.json') and
            paired['selection']==digest(root/'p2/lock.json') and
            paired['assessment']==digest(root/'p2/assessment/index.json') and
            base['folds']==p2['roles'],'Missing historical link')
    for k,r in initial['models'].items():
        tables['val'][k] = r['probabilities'],[r['results']['threshold']]*11,r['results']
    for k,r in p2['models'].items():
        tables['train'][k] = r['probability'],r['thresholds'],paired['summary']['nested']['models'][k]

    for key,arms in [('p2','F'),('i1','IJ'),('g1','GH')]:
        path = root/key
        seal = p2 if key=='p2' else norm_seal.verify(root,key)[0]
        ledger = paired if key=='p2' else read(path/'results/clinical.json')
        records = path/'results'/('records.json' if key=='p2' else 'clinical-records.json')
        require(ledger['selection']==digest(path/'lock.json')==(root/(key+'-selection.sha256')).read_text().strip()
                and ledger['assessment']==paired['assessment'] and (key=='p2' or ledger['records']==digest(records)),
                'Unverified locked records')
        for group,section in [('train','internal'),('val','historical_validation')]:
            data = read(records)[group]
            ids = [i for i,r in enumerate(roster) if r['split']==group]
            folds = roles.tolist() if group=='train' else [-1]*11
            require([(i['i'],i['role']) for i in data['people']]==list(zip(ids,folds,strict=True)),
                    'Unexpected participant or fold order')
            for arm in arms:
                p = np.array([r['clean'][arm] for r in data['people']])
                t = data['thresholds'][arm]
                saved = seal['models'][arm]
                if group=='train':
                    expected = np.array(saved['probability'])
                    require(t==saved['thresholds'] and np.allclose(p,expected,atol=1e-6,rtol=0) and
                            np.array_equal(p>=t,expected>=t),'Wrong nested comparison')
                    if key=='p2':
                        continue
                else:
                    require(t==[saved['refit']['threshold']]*11,'Wrong cutoff')
                prior = ledger['summary'][section]['arms'][arm]['views']['clean']
                tables[group][arm] = p,t,prior

    transfer = transfer_fit.verify(root)
    clean = read(root/'transfer/results/clean.json')
    require(clean['lock']==digest(root/'transfer/lock.json'),'Wrong transfer experiment')
    for group in tables:
        raw = read(root/'transfer/results/clean-records.json')[group]
        ids = [i for i,r in enumerate(roster) if r['split']==group]
        folds = roles.tolist() if group=='train' else [-1]*11
        require([(r['i'],r['role']) for r in raw]==list(zip(ids,folds,strict=True)),'Unpaired transfer records')
        for a,fitrec in transfer['models'].items():
            p = [r['scores'][a] for r in raw]
            t = [r['thresholds'][a] for r in raw]
            if group=='train':
                require(p==fitrec['nested']['probability'] and t==fitrec['nested']['thresholds'],
                        'Altered transfer records')
            else:
                require(t==[fitrec['final']['threshold']]*11,'Wrong transfer cutoff')
            tables[group][a] = p,t,clean['summary'][group]['models'][a]
    return roster,roles,tables


def run(root):
    roster,roles,tables = verify_ledger(root)
    destination = root/'development-tables'
    private(destination)
    result = {}
    for key,records in tables.items():
        rows = [r for r in roster if r['split']==key]
        y = np.asarray([r['y'] for r in rows])
        group = roles if key=='train' else np.zeros(len(rows),int)
        result[key] = {a:summarize(y,p,t,group,prior,rows if key=='train' else None)
                       for a,(p,t,prior) in records.items()}
    required = set('ABCDEFGHIJN')|set(freeze.CONTROLS)|{'K','K0','L'}
    require(set(result['val'])==required and set(result['train'])==required|{'choose_DE'},
            'Unexpected comparator list')
    report = dict(method=digest(Path(__file__)),summary=result,
                  scope='Conditional estimates for a historical development sample only')
    path = destination/'summary.json'
    if path.exists():
        require(read(path)==report,'Previous diagnostic tables differ')
    else:
        write_json(path,report)
    print('Verified descriptive tables. No new model selected or scored.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
