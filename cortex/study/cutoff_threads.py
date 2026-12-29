"""WHV-U2. Descriptive CPU thread-count replay. Retain numerical failures."""
from __future__ import annotations
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import torch

from cortex import cutoff
from cortex.study import centering,cutoff_band,fit,freeze,precision
from cortex.study.cache import write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


def cutoff_direct(logits,y,omit):
    """Direct search using the empirical sensitivity among retained positives."""
    positives=[sum(row)/3 for i,row in enumerate(logits) if i not in omit and y[i]==1]
    require(len(positives)>0 and all(np.isfinite(v) for v in positives),'Invalid positive set')
    return max(t for t in positives if 10*sum(z>=t for z in positives)>=9*len(positives))


def verify_limits(scores,y,descriptor,gold,reported):
    require(len(scores)==len(y)==32 and len(gold)==11 and
            set(y)=={0,1} and sum(y)==21,'Unexpected sample')
    lo,cut,hi=descriptor['endpoints']
    require(cutoff_direct(scores,y,())==cut,'Original threshold mismatch')
    for k in (1,2):
        values=[cutoff_direct(scores,y,skip) for skip in combinations(range(32),k)]
        require(min(values)==(lo if k==2 else cut) and max(values)==hi,
                'Different threshold band')
        above=[sum((sum(x)/3>=v)!=(sum(x)/3>=cut) for v in values) for x in gold]
        require(sum(above)==reported[str(k)]['changed'] and
                sum(t>0 for t in above)==reported[str(k)]['affected'],
                'Decision changes do not match')


def differences(observed,reference):
    a,b=(np.asarray(z,dtype='d') for z in (observed,reference))
    require(a.shape==b.shape and a.size>0 and np.isfinite(a).all() and
            np.isfinite(b).all(),'Invalid observations')
    return dict(n=int(a.size),different=int((a!=b).sum()),
                maximum=float(abs(a-b).max()))


def compare(root,n,lock,nets,card,gold):
    torch.set_num_threads(n)
    model=nets[-1]
    precision.original_batches(root,lock,nets)
    rows=[]
    for i,r in enumerate(fit.manifest(root/'tensors')):
        if r['split']=='val':
            with fit.load_array(root/'tensors',i,r) as test:
                rows.append(model.explain(test['x']))
    raw=differences([c.raw for c in rows],gold['logits'])
    prob=differences([c.probability for c in rows],gold['probabilities'])
    flips=sum(c.called_ad!=(p>=model.threshold)
              for c,p in zip(rows,gold['probabilities'],strict=True))
    details=[cutoff.inspect(card,model,a) for a in rows]
    near=sum(a['near'] for a in details)
    changed=sum(a['minimum'] in (1,2) for a in details)
    if n==4:
        require(raw['different']==prob['different']==flips==0,'Failed primary replay')
    return dict(threads=n,training_exact=True,logits=raw,scores=prob,changes=flips,
                near=near,affected=changed,within_tolerance=max(
                    prob['maximum'],raw['maximum'])<=cutoff.EPS)


def audit(root):
    previous=torch.get_num_threads()
    try:
        folder=root/'cutoff-band'
        lock=freeze.verify_lock(root/'tensors',root/'run')
        proof=read(folder/'summary.json')
        require(lock['candidate']=='E' and proof['lock']==digest(root/'run/lock.json') and
                proof['validation']==digest(root/'report/validation.json') and
                proof['method']==digest(Path(cutoff_band.__file__)) and
                proof['app']==digest(Path(cutoff.__file__)),'Audit inputs changed')
        pkg=read(folder/'descriptor.json')
        card=pkg['cutoff']
        require(pkg['cutoff_sha256']==cutoff.fingerprint(card),'Descriptor mismatch')
        nets={k:centering.original(root,lock,k) for k in [-1,0,1,2,3]}
        cutoff.check_card(card,nets[-1])
        gold=read(root/'report/validation.json')['models']['E']
        y=[r['y'] for r in fit.manifest(root/'tensors') if r['split']=='train']
        verify_limits(lock['arms']['E']['oof_logits'],y,card,gold['logits'],proof['summary'])
        rows=[]
        for n in (4,2,1,6,4):
            row=compare(root,n,lock,nets,card,gold)
            rows.append(row)
            print('CPU threads',n,'within both limits',row['within_tolerance'],flush=True)
        require(rows[0]==rows[-1] and freeze.verify_lock(root/'tensors',root/'run')==lock,
                'Changed replay')
        result=dict(version='WHV-U2',proof=digest(folder/'summary.json'),
                    method=digest(Path(__file__)),summary=rows)
        dest=folder/'threads.json'
        if dest.exists():
            require(read(dest)==result,'Earlier calculation changed')
        else:
            write_json(dest,result)
    finally:
        torch.set_num_threads(previous)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    audit(cli.parse_args().root)
