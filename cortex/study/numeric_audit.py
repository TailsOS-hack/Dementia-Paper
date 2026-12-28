"""Independent CPU replay of all training-only calibration and control fits.

Uses explicit contractions to check vectorized linear algebra without Accelerate
matrix kernels. It cannot modify any checkpoint, cutoff or score.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from cortex.study.freeze import verify_lock,features
from cortex.study.fit import manifest
from cortex.study.prepare import require


def fit(x,y,penalty,calibration=False):
    design=np.column_stack([x,np.ones(len(y))])
    prior=np.array([1.,0.]) if calibration else np.zeros(design.shape[1])
    def f(w):
        eta=np.einsum('ij,j->i',design,w,optimize=False)
        dev=expit(eta)-y
        g=np.einsum('ij,i->j',design,dev,optimize=False)+penalty*(w-prior)
        loss=np.sum(np.logaddexp(0.,eta)-y*eta)+.5*np.sum(penalty*(w-prior)**2)
        require(np.isfinite(g).all() and np.isfinite(loss),'Unstable fit')
        return loss,g
    result=minimize(f,prior,bounds=[(.01,None),(None,None)] if calibration else None,
                    method='L-BFGS-B',jac=True,options=dict(maxiter=500,ftol=1e-12))
    require(result.success,'Audit optimizer failed')
    return result.x


def replay(x,y,folds):
    p=np.empty(len(x))
    for k in range(4):
        valid=folds==k
        m=x[~valid].mean(0)
        s=x[~valid].std(0)
        s[s<1e-8]=1.
        z=(x-m)/s
        penalty=np.r_[np.full(x.shape[1],max(2.,x.shape[1]*.5)),.01]
        theta=fit(z[~valid],y[~valid],penalty)
        p[valid]=np.einsum('ij,j->i',z[valid],theta[:-1],optimize=False)+theta[-1]
    return p


def audit(source,run):
    lock=verify_lock(source,run)
    rows=manifest(source)
    y=np.array([r['y'] for r in rows if r['split']=='train'])
    v=features(source,rows,'train')
    folds=np.array(lock['folds'])
    results={}
    with np.errstate(invalid='raise',divide='raise',over='raise'):
        for name,record in {**lock['arms'],**lock['controls']}.items():
            if name in v:
                logits=replay(v[name],y,folds)
            else:
                logits=np.asarray(record['oof_logits']).mean(1)
            slope,offset=fit(logits,y,np.array([1.,.25]),True)
            p=expit(slope*logits+offset)
            err=float(np.max(np.abs(p-record['oof'])))
            cutoff=max((np.mean(p[y==0]<t),t) for t in p if np.mean(p[y==1]>=t)>=.9)[1]
            calls=np.array(record['oof'])>=record['calibration']['threshold']
            require(err<1e-6 and np.array_equal(p>=cutoff,calls),'Different fitted scores or decisions')
            results[name]=err
    print(len(results),'calibration replays. All training decisions identical. Max absolute difference',
          max(results.values()))
    return results


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('run',type=Path)
    args=cli.parse_args()
    audit(args.source,args.run)
