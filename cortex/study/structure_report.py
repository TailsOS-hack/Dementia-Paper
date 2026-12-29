"""WHV-I1. Conditional intensity gradients and measurement-only control."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit

from cortex import networks
from cortex.study import attribution as xi,structure,paired_stats as metrics
from cortex.study.prepare import require

CONTRASTS = (('I','J'),('I','F'),('J','F'),('F','E'))


def decompose(x,net,result,arm):
    require(arm in structure.KINDS and all(m.kind==arm for m in net.models),
            'Unexpected explanation model')
    details = structure.readout(net,x,result.probability)
    raw = np.asarray(result.raw,'d')
    omit = expit(net.slope*(raw.sum()-raw)/2+net.offset)
    flips = (omit>=net.threshold)!=result.called_ad
    with torch.enable_grad():
        data = net._input(x).detach().requires_grad_(True)
        estimate = networks.score([m(data) for m in net.models],net.slope,net.offset)
        g = torch.autograd.grad(estimate[0],data)[0][0]
    require(torch.isfinite(g).all() and abs(estimate.item()-result.probability)<=1e-6,
            'Input derivative failed to reproduce prediction')
    norm = float(g[0].abs().sum().item())
    require(arm!='J' or (norm==0. and details['spatial']==0.),
            'Unexpected direct spatial response in J')
    mask = x[1]>.1
    measured = x[2:].sum((1,2,3),dtype='d')
    return dict(**details,intensity_l1=norm,missing=int(np.sum(measured[[0,2,3,4,5]]<=0)),
                support=result.display(mask) is not None,positive_ad=result.display(mask,'AD') is not None,
                decile=xi.top(result.signed[mask]) is not None,omitted_changes=int(flips.sum()),
                member_range=float(np.ptp(omit)),omitted_spatial_class_change=bool(
                    (details['without_spatial']>=net.threshold)!=result.called_ad))


def explanations(people,cuts,y):
    group = metrics.draws(y)
    data = {}
    for a in structure.KINDS:
        rows = [r['clean'][a+'_detail'] for r in people]
        require(len(rows)==len(cuts[a])==len(y),'Explanation rows changed')
        value = lambda k:np.asarray([r[k] for r in rows],dtype='d')
        spatial = value('spatial')
        p = [r['clean'][a] for r in people]
        regional = np.asarray([sum(r['terms'].values()) for r in rows])
        data[a] = dict(n=len(rows),replay=float(value('replay').max()),
                spatial_logit_sd=float(np.std(spatial,ddof=1)),
                regional_logit_sd=float(np.std(regional,ddof=1)),
                spatial_changes=int(value('omitted_spatial_class_change').sum()),
                missing=int((value('missing')>0).sum()),
                without_spatial=metrics.details(y,value('without_spatial'),cuts[a]),
                score_change=metrics.summarize(abs(value('without_spatial')-p),group),
                supported=int(value('support').sum()),positive_ad=int(value('positive_ad').sum()),
                decile_ad=int(value('decile').sum()),
                intensity_l1=metrics.summarize(value('intensity_l1'),group),
                member_change=int((value('omitted_changes')>0).sum()),
                member_range=metrics.summarize(value('member_range'),group))
    return data


def priority(data):
    i,j = (data['arms'][a] for a in structure.KINDS)
    delta = data['differences']['I_J']
    lo = delta['clean_balanced']['ci']
    ai,aj = (b['views']['clean']['auroc'] for b in (i,j))
    checks = dict(benefit=lo is not None and lo[0]>0,
                  stress=delta['stressed_balanced']['mean']>=0,
                  coverage=all(v['scored']>=j['views'][k]['scored'] for k,v in i['views'].items()),
                  rank=ai is not None and aj is not None and ai>=aj,
                  both_classes=all(not v['collapsed'] for v in i['views'].values()))
    return dict(criteria=checks,recommend_fresh_test=all(checks.values()))


if __name__=='__main__':
    from cortex.study import norm_report
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    norm_report.clinical(cli.parse_args().root,'i1')
