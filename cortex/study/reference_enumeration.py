"""Secondary computational check of X5 findings on the 11 reused cases.

Numerical comparisons only. No redefinition of endpoints. This audit enumerates
all 256 choices at every position in the original upper decile, using NumPy's
independent X3 network calculation, then compares the aggregate estimates.
"""
import itertools
import json
from pathlib import Path
import argparse

import numpy as np
from cortex.study import centering as cpu,reference_fields,freeze
from cortex.study.overlap import read
from cortex.study.prepare import require,digest
from cortex.study.reference_bounds import identity,save

def check(root):
    from cortex.study.cache import private
    file = root/'reference-bounds/bridge.json'
    private(file.parent)
    origin = digest(file)
    study = read(file)
    require(study['id']=='WHV-X5' and study['signature']==identity(root,'bridge') and
            study['source']=='bridge','Wrong X5 inputs')
    target = study['summary']
    lock = freeze.verify_lock(root/'tensors',root/'run')
    net = cpu.original(root, lock, -1)
    w = cpu.weights(net.models)
    cal = dict(slope=net.slope, offset=net.offset, threshold=net.threshold)
    coefficient = np.mean([a['centre']*a['regional.weight'][0]/a['spread'] for a in w], axis=0)
    corners = np.array(list(itertools.product((0,1),repeat=8)))
    verify = []
    n = 0
    error = 0.
    for _,_,x,prior,stored in reference_fields.bridge(root):
        info = cpu.replay(x,w,cal)
        p = info['score']
        require((prior>=net.threshold)==(p>=net.threshold) and abs(p-prior)<1e-6,'Different predictions')
        sgn = 1 if p>=net.threshold else -1
        keep = x[1]>.1
        require(np.max(abs(info['maps']['original']-stored))<1e-6,'Different map')
        factor = p*(1.-p)/(16**3)
        old = info['maps']['original'][keep]*sgn
        raw = cpu.pool(x[1:].astype(np.float64),4)
        mask = raw[0]/raw[0].mean()
        # Explicitly construct both allocations of the original subtraction.
        cost = []
        for j in range(8):
            t = raw[j+1]
            tissue = t/t.mean() if t.mean()>1e-12 else mask
            step = sgn*factor*net.slope*coefficient[j]
            cost.append([cpu.interpolate(step*q)[keep] for q in [mask,tissue]])
        cost = np.array(cost)
        error = max(error,np.max(abs((old-cost[:,0].sum(0))-sgn*info['maps']['foreground'][keep])))
        k=(old.size+9)//10
        which=np.argsort(-old,kind='stable')[:k]
        require(old[which[-1]]>1e-12 and np.ptp(old)>1e-12,'Missing decile')
        sel=np.zeros(len(old),bool)
        sel[which]=True
        def contrast(a):
            return (a[...,sel].mean(-1)-a[...,~sel].mean(-1))/factor
        group = contrast(old)
        cells = contrast(cost)
        region = old[which]
        weights = cost[...,which]
        low,high = np.full(k,np.inf),np.full(k,-np.inf)
        vector = []
        for vertex in corners:
            heat = region - weights[np.arange(8),vertex,:].sum(0)
            low=np.minimum(low,heat)
            high=np.maximum(high,heat)
            vector.append(group-cells[np.arange(8),vertex].sum())
        e=max(1e-12,np.max(abs(old))*.01)
        verify.append((float(np.mean((low< -1e-12)&(high>1e-12))),
                       float(np.mean((low< -e)&(high>e))),np.array(vector)))
        n+=k*len(corners)
    scores = np.mean([v[2] for v in verify],0)
    estimates = dict(top_both=float(np.mean([v[0] for v in verify])),
                     top_wide=float(np.mean([v[1] for v in verify])),
                     minimum=float(scores.min()),maximum=float(scores.max()))
    diff = {k:abs(v-(target['shared'][k] if k in ('minimum','maximum') else
                      target['estimates'][k]['mean'])) for k,v in estimates.items()}
    report = dict(n=len(verify),position_choices=n,max_error=float(error),estimates=estimates,
                  difference=diff,origin=origin,program=digest(Path(__file__)),
                  calculation=digest(Path(cpu.__file__)))
    print(json.dumps(report,allow_nan=False,indent=2))
    require(len(verify)==target['eligible']==11 and error<1e-10,'Different denominator or intercept')
    require(max(diff.values())<.0005,'Enumeration disagrees')
    require(digest(file)==origin and identity(root,'bridge')==study['signature'] and
            freeze.verify_lock(root/'tensors',root/'run')==lock,'Source changed')
    save(file.with_name('enumeration.json'),report)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    check(cli.parse_args().root)
