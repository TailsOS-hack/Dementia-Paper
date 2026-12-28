"""Replay the sealed model on the 11 historical validation scans only."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit

from cortex.inference import Ensemble
from cortex.networks import ARMS, SEEDS
from cortex.study import statistics as stats
from cortex.study.freeze import verify_lock, control_logits, features
from cortex.study.fit import Partition, manifest
from cortex.study.cache import private, write_json
from cortex.study.prepare import digest, require


def score_ensemble(ensemble, data, out):
    scores=[]
    logits=[]
    details=[]
    for i in range(len(data.ids)):
        x,v,y=data.batch([i],'cpu')
        start=time.perf_counter()
        probs, raw = ensemble.predict(x,v)
        seconds = time.perf_counter()-start
        item = ensemble.explain(x,v)
        require(abs(item.probability-probs[0])<=1e-6 and
                np.max(abs(raw[0]-item.raw))<=1e-6,'Explanation replay differs.')
        scores.append(float(probs[0]))
        logits.append(raw[0].tolist())
        details.append(dict(seconds=seconds,layer=item.layer,parity=item.error,
                            ad_positive=bool(item.target('AD').max()>1e-12),
                            predicted_positive=bool(item.target().max()>1e-12)))
        np.savez_compressed(out/f'{data.arm}_{i:02}.npz',signed=item.signed,components=item.components)
    return np.asarray(scores), np.asarray(logits), details


def audit(source,run,report):
    private(report)
    torch.set_num_threads(4)
    lock=verify_lock(source,run)
    rows=manifest(source)
    y=np.array([r['y'] for r in rows if r['split']=='val'])
    require(len(y)==11 and y.sum()==7,'Validation roster changed')
    outcomes={}
    private(report/'attribution')
    for arm in ARMS:
        assembly=lock['arms'][arm]
        ensemble=Ensemble.load(run/'frozen'/f'{arm}.pt',assembly['sha256'])
        data=Partition(source,arm,'val')
        p,raw,details=score_ensemble(ensemble,data,report/'attribution')
        c=assembly['calibration']
        model=dict(probabilities=p.tolist(),logits=raw.tolist(),explanation=details,
                   results=stats.evaluate(y,p,c['threshold']),seeds={})
        for j,seed in enumerate(SEEDS):
            z=expit(raw[:,j]*c['slope']+c['offset'])
            model['seeds'][str(seed)]=stats.evaluate(y,z,c['threshold'])
        outcomes[arm]=model
        del data
        print(f'{arm} · completed matched scoring and explanation parity.',flush=True)
    for name,x in features(source,rows,'val').items():
        rec=lock['controls'][name]
        c=rec['calibration']
        p=expit(control_logits(x,rec['model'])*c['slope']+c['offset'])
        outcomes[name]=dict(probabilities=p.tolist(),results=stats.evaluate(y,p,c['threshold']))
    comparisons={}
    for b,a in [('B','A'),('C','B'),('D','B'),('E','D'),('N','B'),('E','regional'),('D','mask')]:
        def pair_value(k):
            return outcomes[k]['probabilities'],outcomes[k]['results']['threshold']
        comparisons[b+'-'+a]=stats.paired(y,['development']*len(y),np.arange(len(y)),
                                          *pair_value(b),*pair_value(a))
    record=dict(version=lock['version'],candidate=lock['candidate'],lock=digest(run/'lock.json'),
                models=outcomes,comparisons=comparisons)
    write_json(report/'validation.json',record)
    for k,m in outcomes.items():
        r=m['results']
        print(f'{k:14s}  correct {r["correct"]}/{len(y)}  balanced {r["balanced_accuracy"]:.3f}  '
              f'AUROC {r["auroc"]:.3f}  Brier {r["brier"]:.3f}  TP {r["tp"]}  TN {r["tn"]}')
    print('Paired difference B-A',comparisons['B-A']['delta'],comparisons['B-A']['ci'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('source','run','report'):
        cli.add_argument(name,type=Path)
    a=cli.parse_args()
    audit(a.source,a.run,a.report)
