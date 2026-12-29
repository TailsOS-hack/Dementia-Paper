"""WHV-U2. Exact sensitivity of the deployed E cutoff to one or two omissions."""
from __future__ import annotations
import argparse
from itertools import combinations
import math
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
import torch

from cortex import cutoff
from cortex.study import centering,fit,freeze,precision,statistics as stats
from cortex.study.cache import private,write_json
from cortex.study.prepare import require,digest
from cortex.study.overlap import read


def changes(n,m,u,d):
    """How many of all d-record omissions change the decision? n AD, m CN."""
    require(all(type(k) is int for k in (n,m,u,d)) and n>d>=0 and m>d
            and 0<=u<=n,'Impossible deletion experiment')
    original=u>=n//10+1
    total=switched=0
    for a in range(d+1):
        for j in range(a+1):
            count=math.comb(u,j)*math.comb(n-u,a-j)*math.comb(m,d-a)
            total+=count
            if (u-j>=(n-a)//10+1)!=original:
                switched+=count
    require(total==math.comb(n+m,d),'Wrong number of deletions')
    return switched


def derive(y,inner,outer,cal):
    """Return aggregate comparisons and a private fitted boundary descriptor."""
    y=stats.labels(y)
    inner,outer=(np.asarray(v,dtype='d') for v in (inner,outer))
    require(y.shape==inner.shape==(32,) and y.sum()==21 and outer.ndim==1 and
            len(outer)>0 and np.isfinite(inner).all() and np.isfinite(outer).all(),
            'Expected complete calibration and evaluation scores')
    base=stats.calibrate(y,inner)[0]
    require(cal==base and cal['slope']>0,'Original calibration no longer matches')
    bounds=np.sort(inner[y==1])[1:4].tolist()
    z=np.array(bounds)
    original=outer>=z[1]
    margin=expit(cal['slope']*outer+cal['offset'])-cal['threshold']
    require(np.array_equal(original,margin>=0),'Baseline numerical discrepancy')
    u=np.count_nonzero(inner[y==1,None]<=outer,axis=0)
    lower,upper=z.copy(),z.copy()
    result=dict(n=len(outer),original_ties=int((margin==0).sum()),
                original_near=int((abs(margin)<=cutoff.EPS).sum()))
    affected=[]
    for d in (0,1,2):
        flipped=np.zeros(len(outer),int)
        low,high=np.inf,-np.inf
        ties=near=replays=0
        for deleted in combinations(range(32),d):
            keep=np.ones(32,bool)
            keep[list(deleted)]=False
            yk,v=y[keep],inner[keep]
            c,_=stats.calibrate(yk,v)
            t,a,b=c['threshold'],c['slope'],c['offset']
            raw=np.sort(v[yk==1])[int(yk.sum())//10]
            low,high=min(raw,low),max(raw,high)
            require(raw in bounds and a>0 and abs(expit(a*raw+b)-t)<=1e-14
                    and cutoff.EPS<t<1-cutoff.EPS,'Ordered threshold not reproduced')
            # Include the interval within 1e-6 of the refitted threshold.
            hit=z==raw
            lower[hit]=np.minimum(lower[hit],(logit(t-cutoff.EPS)-b)/a)
            upper[hit]=np.maximum(upper[hit],(logit(t+cutoff.EPS)-b)/a)
            dist=expit(a*outer+b)-t
            require(np.array_equal(dist>=0,outer>=raw),'Recalibration changed a raw decision')
            flipped+=(dist>=0)!=original
            ties+=int((dist==0).sum())
            near+=int((abs(dist)<=cutoff.EPS).sum())
            replays+=1
        target=[changes(21,11,int(k),d) for k in u]
        require(replays==math.comb(32,d) and np.array_equal(flipped,target)
                and low==z[0 if d==2 else 1] and high==z[2 if d else 1],
                'Analytic result disagrees with exhaustive refitting')
        if d:
            affected.append(flipped>0)
            result[str(d)]=dict(refits=replays,comparisons=replays*len(outer),
                affected=int((flipped>0).sum()),changed=int(flipped.sum()),
                to_ad=int(flipped[~original].sum()),to_cn=int(flipped[original].sum()),
                ties=ties,near=near)
    minimum=np.where(affected[0],1,np.where(affected[1],2,0))
    require(np.array_equal(minimum,[cutoff.at_raw(float(v),*bounds) for v in outer]),
            'Wrong smallest omission size')
    result.update(ever=int((minimum>0).sum()),pair_only=int((minimum==2).sum()))
    return result,dict(endpoints=bounds,guards=np.column_stack((lower,upper)).tolist())


def run(root):
    torch.set_num_threads(4)  # Match the original WHV-P1 validation environment.
    out=root/'cutoff-band'
    private(out)
    lock=freeze.verify_lock(root/'tensors',root/'run')
    identity=digest(root/'run/lock.json')
    report=read(root/'report/validation.json')
    require(lock['candidate']==report['candidate']=='E' and report['lock']==identity and
            (root/'selection.sha256').read_text().strip()==identity,'Incorrect selection')
    record=lock['arms']['E']
    cal=record['calibration']
    roster=fit.manifest(root/'tensors')
    y=np.array([r['y'] for r in roster if r['split']=='train'])
    nets={k:centering.original(root,lock,k) for k in (-1,0,1,2,3)}
    model=nets[-1]
    require(record['sha256']==model.fingerprint,'Wrong model identity')
    inner=precision.original_batches(root,lock,nets).mean(1)
    require(np.array_equal(stats.calibrate(y,inner)[1],record['oof']),
            'Wrong original calibration scores')
    observed=report['models']['E']
    validation=[]
    for i,r in enumerate(roster):
        if r['split']=='val':
            with fit.load_array(root/'tensors',i,r) as f:
                validation.append(model.explain(f['x']))
    logits=np.array([e.raw for e in validation])
    require(len(validation)==11 and np.array_equal(logits,observed['logits']) and
            np.array_equal([e.probability for e in validation],observed['probabilities']),
            'Original validation replay failed')
    require(all(e.called_ad==(x>=cal['threshold']) for e,x in zip(validation,
            expit(cal['slope']*logits.mean(1)+cal['offset']),strict=True)),
            'Different original decision')
    results,bands=derive(y,inner,logits.mean(1),cal)
    card=dict(version=cutoff.VERSION,model=model.fingerprint,counts=[21,11],
              slope=cal['slope'],offset=cal['offset'],threshold=cal['threshold'],**bands)
    details=[cutoff.inspect(card,model,e) for e in validation]
    results.update(near_app=sum(1 for item in details if item['near']),
                   app_check=sum(1 for item in details if item['minimum'] in (1,2)))
    require(lock==freeze.verify_lock(root/'tensors',root/'run') and
            report==read(root/'report/validation.json'),'Evaluation inputs changed')
    for filename,data in [('descriptor',dict(cutoff=card,cutoff_sha256=cutoff.fingerprint(card))),
          ('summary',dict(version=cutoff.VERSION,lock=identity,method=digest(Path(__file__)),
           app=digest(Path(cutoff.__file__)),validation=digest(root/'report/validation.json'),
           plan=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/cutoff-band.md'),
           summary=results))]:
        path=out/(filename+'.json')
        if path.exists():
            require(read(path)==data,'Earlier record changed')
        else:
            write_json(path,data)
    print('Both thresholds and exact decision counts verified.',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    run(cli.parse_args().root)
