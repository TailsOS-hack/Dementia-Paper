"""Post-hoc readout analysis of the frozen E model. No alternate model is trained.

Motivated by the shared validation classification totals with the regional baseline
and very small changes under intensity-only perturbations. This analysis is
exploratory, outside the prespecified diagnostic contrasts, and cannot select arms.
"""
from __future__ import annotations
from pathlib import Path
import json
import argparse
import numpy as np
import torch
from scipy.special import expit
from cortex.inference import Ensemble
from cortex.networks import WIDTH
from cortex.geometry import CHANNELS
from cortex.study import attribution as xi,statistics as stats
from cortex.study.freeze import verify_lock
from cortex.study.fit import load_array,manifest
from cortex.study.prepare import require,digest
from cortex.study.cache import private,write_json


@torch.no_grad()
def branches(net,x):
    """Resolve convolutional readout with its bias vs. eight standardized fractions."""
    require(net.arm=='E','Exploratory analysis applies to E only')
    t=net._input(x)
    results=[]
    for model in net.models:
        v,a=model(t,capture=True)
        pooled=a.mean((2,3,4))
        spatial=model.fc(pooled[:,:WIDTH]).flatten()
        w=model.regional.weight[0]
        regional=(pooled[:,WIDTH:]-model.centre)/model.spread*w
        err=float(abs(spatial+regional.sum(1)-v).max())
        require(err<1e-5,'Unexplained logit component')
        results.append(torch.cat([spatial[:,None],regional],1))
    return torch.stack(results).mean(0).numpy().astype('d')


def mass(cam,include):
    all_pos=cam.sum(dtype='d')
    return float(cam[~include].sum(dtype='d')/all_pos) if all_pos>1e-12 else None


def variability(a,b,score):
    """SDs describe variation across people, not additive variance percentages."""
    r=dict(spatial_sd=float(a.std(ddof=1)),regional_sd=float(b.std(ddof=1)),
           total_sd=float((a+b).std(ddof=1)),
           spatial_rank=xi.signed_rank(a,score),regional_rank=xi.signed_rank(b,score))
    return r


def analyze(tensors,run,report,out):
    private(out)
    torch.set_num_threads(3)
    lock=verify_lock(tensors,run)
    require(lock['candidate']=='E','Wrong research lock')
    card=json.loads((report/'validation.json').read_text())
    require(digest(run/'lock.json')==card['lock'],'Validation copy mismatch')
    net=Ensemble.load(run/'frozen/E.pt',lock['arms']['E']['sha256'])
    rows=[(i,r) for i,r in enumerate(manifest(tensors)) if r['split']=='val']
    require(len(rows)==11,'Wrong development subset')
    parts=[]
    profile=[]
    scores=np.array(card['models']['E']['probabilities'])
    comparisons=np.array(card['models']['regional']['probabilities'])
    for j,(i,r) in enumerate(rows):
        with load_array(tensors,i,r) as arr:
            x=arr['x']
        values=branches(net,x)[0]
        parts.append(values)
        e=net.explain(x)
        require(abs(e.probability-scores[j])<1e-6,'Replay mismatch')
        profile.append(dict(outside_ad=mass(e.target('AD'),x[1]>0),
                            outside_call=mass(e.target(),x[1]>0),
                            low_occupancy_ad=mass(e.target('AD'),x[1]>.1),
                            low_occupancy_call=mass(e.target(),x[1]>.1)))
    parts=np.stack(parts)
    spatial,regional=parts[:,0],parts[:,1:].sum(1)
    def apply(z):
        return expit(net.slope*z+net.offset)
    replay=apply(spatial+regional)
    error=float(abs(replay-scores).max())
    require(error<1e-6,'Readout replay mismatch')
    summary=variability(spatial,regional,scores)
    summary.update({k:xi.summary([r[k] for r in profile]) for k in profile[0]})
    summary['replay_max']=error
    summary['raw_features']={k:dict(sd=float(parts[:,i+1].std(ddof=1)),mean_abs=float(abs(parts[:,i+1]).mean()))
                             for i,k in enumerate(CHANNELS[2:])}
    y=np.array([r['y'] for _,r in rows])
    summary['ablations']={}
    for key,value in (('regional_only',regional),('spatial_only',spatial)):
        p=apply(value)
        summary['ablations'][key]=dict(evaluation=stats.evaluate(y,p,net.threshold),
                                       score_change=xi.summary(abs(scores-p)),
                                       disagreements=int(((p>=net.threshold)!=(scores>=net.threshold)).sum()))
    summary['simple_comparator']=dict(rank=xi.signed_rank(comparisons,scores),
                disagreements=int(np.sum((scores>=net.threshold)!=
                                         (comparisons>=lock['controls']['regional']['calibration']['threshold']))))
    write_json(out/'readouts.json',dict(method=digest(Path(__file__)),lock=card['lock'],summary=summary))
    print('Logit components and map support verified on all 11 development inputs.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('tensors','run','report','out'):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    analyze(a.tensors,a.run,a.report,a.out)
