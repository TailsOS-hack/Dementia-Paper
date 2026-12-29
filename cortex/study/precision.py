"""WHV-X3B. Diagnose arithmetic differences without moving a locked cutoff.

This follow-up keeps the aborted WHV-X3 script intact. Each pre-existing split
must independently pass every X3 rule to release its aggregate map comparisons.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import numpy as np
import torch
from scipy.special import expit
from cortex.study import centering as audit,fit,freeze,attribution as xi
from cortex.study.cache import private,write_json
from cortex.study.prepare import require,digest
from cortex.study.overlap import read


def decision_comparison(gold,values,threshold):
    a,b = (np.asarray(r,dtype='d') for r in (gold,values))
    require(a.ndim==1 and b.shape==a.shape and len(a)>0 and
            np.isfinite(a).all() and np.isfinite(b).all() and 0<=threshold<=1 and
            min(a.min(),b.min())>=0 and max(a.max(),b.max())<=1,'Unpaired scores')
    tied = a==threshold
    diff = (a>=threshold)!=(b>=threshold)
    return dict(n=int(a.size),maximum=float(abs(a-b).max()),tied_reference=int(tied.sum()),
                changed=int(diff.sum()),changed_ties=int((diff&tied).sum()),
                changed_away_from_tie=int((diff&~tied).sum()))


def original_batches(root,lock,nets):
    """Repeat P1 outer-fold inference exactly. No threshold search or calibration fit."""
    data = fit.Partition(root/'tensors','E','train')
    roles = np.asarray(lock['folds'])
    require(np.array_equal(data.folds,roles),'Different folds')
    orig = lock['arms']['E']
    logits = np.full((len(roles),3),np.nan)
    for i in range(4):
        held = np.flatnonzero(roles==i)
        for j,net in enumerate(nets[i].models):
            logits[held,j] = fit.predict(net,data,held)
    require(np.array_equal(logits,orig['oof_logits']),'Batched logits no longer match original')
    return logits


def formats(logits,cal):
    v = np.asarray(logits,dtype='d')
    require(v.ndim==2 and v.shape[1]==3 and len(v)>0 and np.isfinite(v).all(),'Expected three members')
    a,b = cal['slope'],cal['offset']
    require(np.isfinite(a) and a>0 and np.isfinite(b),'Invalid calibration')
    # Route one record at a time, just as the explanation graph does.
    z = torch.tensor(v,dtype=torch.float32)
    require(torch.isfinite(z).all(),'Overflow in single precision')
    scores = [float(torch.sigmoid(row[:,None].mean(0)*a+b)[0]) for row in z]
    return dict(double=expit(a*v.mean(1)+b),single=np.array(scores))


def eligible(metrics,tests):
    """A single disagreement or failed limit blocks the entire affected split."""
    require(set(tests)=={'original_single','numpy','numpy_vs_single'},'Incomplete comparison')
    try:
        audit.verify(metrics,all(t['changed']==0 for t in tests.values()) and
                     tests['original_single']['maximum']<=1e-6)
    except ValueError:
        return False
    return True


def analyze(root,lock,old,nets,params,group):
    require(group in ('val','train'),'Not a development group')
    train = group=='train'
    arm = lock['arms']['E']
    cal = arm['calibration']
    threshold = cal['threshold']
    rows = [(i,r) for i,r in enumerate(fit.manifest(root/'tensors')) if r['split']==group]
    gold = np.array(arm['oof'] if train else old['models']['E']['probabilities'])
    raw = (original_batches(root,lock,nets) if train else
           np.asarray(old['models']['E']['logits']))
    fmt = formats(raw,cal)
    if train:
        require(np.array_equal(fmt['double'],gold),'Original calibration differs')
    estimates = {k:[] for k in audit.TOL}
    direct,independent,singles,observations = [],[],[],[]
    for j,(i,r) in enumerate(rows):
        with fit.load_array(root/'tensors',i,r) as a:
            x = a['x']
        role = lock['folds'][j] if train else -1
        base = nets[role].explain(x)
        if not train:
            with np.load(root/'report/attribution'/f'E_{j:02}.npz',allow_pickle=False) as a:
                require(np.array_equal(base.signed,a['signed']),'Stored map replay failed')
        direct.append(base.probability)
        singles.append(base.raw)
        result = audit.replay(x,params[role],cal)
        independent.append(result['score'])
        estimates['identity'].append(result['identity'])
        estimates['logit'].append(float(np.max(abs(result['logits']-base.raw))))
        estimates['map'].append(float(abs(result['maps']['original']-base.signed).max()))
        estimates['score'].append(max(abs(result['score']-base.probability),abs(result['score']-gold[j])))
        observations.append(audit.compare(result,x[1]>.1))
        print(f'X3B {group} · {j+1}/{len(rows)} numerical checks',flush=True)
    compare = lambda x:decision_comparison(gold,x,threshold)
    require(len(rows)==len(gold)==len(raw),'Wrong comparison denominator')
    tests = dict(original_single=compare(direct),numpy=compare(independent),
                 numpy_vs_single=decision_comparison(direct,independent,threshold))
    single = formats(singles,cal)
    audit_methods = dict(stored_logits_double=compare(fmt['double']),stored_logits_single=compare(fmt['single']),
                         single_logits_double=compare(single['double']),single_logits_single=compare(single['single']))
    require(np.array_equal(single['single'],direct),'Did not reconstruct float32 inference path')
    maximum = {k:max(v) for k,v in estimates.items()}
    complete = eligible(maximum,tests)
    summary = dict(n=len(rows),maximum=maximum,decision_checks=tests,calculation=audit_methods,
                   single_vs_recorded_logit=float(np.max(np.abs(np.array(singles)-raw))),
                   maximum_above_app_tolerance=int(sum(k>1e-6 for k in estimates['score'])),
                   permitted=complete)
    if complete:
        summary['estimates'] = {k:xi.summary([r[k] for r in observations]) for k in observations[0]}
        summary['counts'] = {k:sum(r[k] for r in observations) for k in observations[0]
                             if k.endswith('_eligible') or k in ('terms','opposite','positive_hidden')}
    return summary


def run(root):
    out = root/'precision'
    private(out)
    torch.set_num_threads(4)
    lock = freeze.verify_lock(root/'tensors',root/'run')
    report = read(root/'report/validation.json')
    require(lock['candidate']=='E' and report['lock']==digest(root/'run/lock.json'),'Wrong candidate')
    nets = {k:audit.original(root,lock,k) for k in (-1,0,1,2,3)}
    params = {k:audit.weights(n.models) for k,n in nets.items()}
    summary = {k:analyze(root,lock,report,nets,params,k) for k in ('val','train')}
    require(freeze.verify_lock(root/'tensors',root/'run')==lock,'Changed lock')
    write_json(out/'summary.json',dict(version='WHV-X3B',pilot=report['lock'],summary=summary,
               original_audit=digest(Path(audit.__file__)),statistics=digest(Path(xi.__file__)),
               method=digest(Path(__file__)),limits=audit.TOL))
    print('Numerical audit completed. Interpretability checks released per passing split only.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
