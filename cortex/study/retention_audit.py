"""A second calculation of WHV-X6 on the 11 development scans.

Construct the signed fields with NumPy, select positions afresh, then solve
the full dual directly. No transfer data, images or participant-level exports.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from cortex.study import centering as cpu,freeze,reference_fields,reference_retention as x6
from cortex.study.cache import private
from cortex.study.prepare import digest,require


def dual(table):
    """Eight aggregate constraints, one bounded weight for every position.

    For each j, append a nonpositive slack s_j <= sum_i d_ji q_i.
    Maximize a.q + sum_j s_j. The negatives of the inequality marginals
    supply a feasible candidate after clipping. Check both endpoints directly.
    """
    t = np.asarray(table,dtype='d')
    require(t.ndim==2 and t.shape[0]==9 and t.shape[1]>0 and np.isfinite(t).all(),
            'Invalid dual inputs')
    n = t.shape[1]
    scaled = t*n
    answer = linprog(np.r_[-scaled[0],-np.ones(8)],A_ub=np.c_[-scaled[1:],np.eye(8)],
                     b_ub=np.zeros(8),bounds=[(0.,1.)]*n+[(None,0.)]*8,method='highs-ipm',
                     options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,
                              'ipm_optimality_tolerance':1e-10})
    require(answer.success and np.isfinite(answer.fun),'Direct dual did not solve')
    q = np.clip(answer.x[:n],0.,1.)
    u = np.clip(-answer.ineqlin.marginals,0.,1.)
    sums = [math.fsum(row*q) for row in t]
    lower = max(0.,sums[0]+math.fsum(min(0.,v) for v in sums[1:]))
    value = t[0]+np.sum(t[1:]*u[:,None],axis=0)
    upper = math.fsum(np.maximum(0.,value))
    estimate = float(-answer.fun/n)
    require(max(abs(upper-lower),abs(estimate-upper),abs(estimate-lower))<=1.e-7,
            'Inconsistent dual optimum')
    return dict(minimum=estimate,lo=lower,hi=upper)


def terms(info,x,sign,weight,cal):
    """Directly redistribute each uncentered subtraction and lift its change."""
    mask = x[1]>.1
    old = info['maps']['original'][mask]*sign
    n = (len(old)+9)//10
    idx = np.argsort(-old,kind='stable')[:n]
    require(0<n<len(old) and old[idx[-1]]>1e-12 and np.ptp(old)>1e-12,'Undefined support')
    den = math.fsum(old[idx])
    f = info['maps']['foreground'][mask][idx]*sign/den
    source = cpu.pool(x[1:].astype('d'),4)
    common = source[0]/source[0].mean()
    p = info['score']
    gain = cal['slope']*p*(1.-p)*sign/(common.size*den)
    changes = []
    for j,tissue in enumerate(source[1:]):
        t = tissue/tissue.mean() if tissue.mean()/max(source[0].mean(),.01)>1e-12 else common
        changes.append(cpu.interpolate((common-t)*weight[j]*gain)[mask][idx])
    return np.vstack([f,*changes])


def check(root):
    chosen,source = x6.verified_choice(root)
    expected = x6.source_check(root,'bridge')
    lock = freeze.verify_lock(root/'tensors',root/'run')
    network = cpu.original(root,lock,-1)
    weights = cpu.weights(network.models)
    cal = dict(slope=network.slope,offset=network.offset,threshold=network.threshold)
    weight = np.mean([m['centre']*m['regional.weight'][0]/m['spread'] for m in weights],axis=0)
    tables = []
    for _,_,x,p,archive in reference_fields.bridge(root):
        info = cpu.replay(x,weights,cal)
        require(abs(p-info['score'])<=1.e-6 and (p>=cal['threshold'])==(info['score']>=cal['threshold'])
                and np.max(np.abs(archive-info['maps']['original']))<=1.e-6,'Different input replay')
        tables.append(terms(info,x,1. if p>=cal['threshold'] else -1.,weight,cal))
    matrix = np.concatenate(tables,axis=1)/len(tables)
    require(matrix.shape==(9,expected['positions']) and len(tables)==expected['eligible']==11,
            'Unmatched positions')
    result = dual(matrix)
    values = {}
    for name,v in [('foreground',np.zeros(8)),('tissue',np.ones(8)),('locked',chosen)]:
        ratios = [math.fsum(np.maximum(0.,z[0]+np.sum(z[1:]*v[:,None],axis=0))) for z in tables]
        q = np.quantile(ratios,[.25,.5,.75])
        values[name] = dict(mean=math.fsum(ratios)/11,median=float(q[1]),iqr=[float(q[0]),float(q[2])])
    difference = {k:abs(values[k]['mean']-target) for k,target in expected['demonstration'].items()}
    difference.update(locked=abs(values['locked']['mean']-expected['optimum']['achieved']),
                      minimum=abs(result['minimum']-expected['optimum']['achieved']))
    report = dict(method=digest(Path(__file__)),calculation=digest(Path(cpu.__file__)),
                  source=source,summary=values,reference=result,difference=difference,n=11,
                  positions=matrix.shape[1])
    print('Independent estimate',result['minimum'],'largest discrepancy',max(difference.values()))
    require(max(difference.values())<.0005,'Discrepancy between implementations')
    require(source==x6.verified_choice(root)[1] and lock==freeze.verify_lock(root/'tensors',root/'run'),
            'Source changed')
    folder = root/x6.ROOT
    private(folder)
    x6.x5.save(folder/'audit.json',report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    check(parser.parse_args().root)
