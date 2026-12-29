"""WHV-L13. Rebuild the common offset and verify every whole-scan reduction."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import scipy
import torch

from cortex.study import (brainlat_prepare as prep, center_capture as capture,
                          center_lock as previous, center_sampling as groups,
                          center_train as base, neighborhood as nets)
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def controls(rows, table, raw):
    """Verify coefficients, scaling, training membership and previous omitted logits."""
    previous.confirm_raw(rows,raw)
    fields=[{'J':groups.shape_terms([r['ratios']])[0].tolist()} if r['accepted'] else {}
            for r in rows]
    result={}
    for mask in groups.SPLITS:
        fit=groups.fit_control(rows,fields,mask,'J')
        require(fit==table[str(mask)]['J'],'Original offset model changed')
        result[mask]=fit['model']
        for i,r in enumerate(rows):
            if groups.group_key(r['origin']['center'])&mask:
                require(str(mask) not in raw[i], 'Unexpected source prediction')
            elif r['accepted']:
                score=float(groups.logits([fields[i]['J']],fit['model'])[0])
                require(i not in fit['indices'] and raw[i][str(mask)]['J']==[score],
                        'Unverified out-of-source offset')
    return result


def version(root):
    parent=root/base.FOLDER
    return dict(inputs=digest(root/prep.INPUT/'index.json'),base=digest(parent/'controls.json'),
                proofs=digest(parent/'repeated.json'),labels=digest(root/capture.FOLDER/'index.json'),
                algorithm=digest(Path(__file__)),scipy=scipy.__version__,
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (prep,capture,previous,groups,base,nets)})


def source(root,repeat):
    folder=root/(base.FOLDER+('-repeat' if repeat else ''))
    lock,proof,rows,raw=previous.verify(root,folder)
    prior=read(root/base.FOLDER/'repeated.json')
    require(prior['scores_equal'] and prior['calibrations_equal'] and prior['maximum']==0
            and prior['identical']==prior['history']==prior['n']==base.N_FITS
            and prior['epochs']==base.N_FITS*base.nets.EPOCHS
            and prior['locks']==[digest(root/(base.FOLDER+t)/'lock.json') for t in ('','-repeat')]
            and proof['controls']==version(root)['base'], 'No matching L1 replication')
    require(len(rows)==281 and sum(r['accepted'] for r in rows)==258, 'Different denominator')
    capture.verify(root,rows)
    registry=controls(rows,read(folder/'controls.json'),raw)
    return rows,registry,raw,lock


def grid(root,row):
    c=row['coverage']
    require(c['acquired']==row['shape'][0] and c['covered']==c['brain']==row['brain_axes'][0]>0
            and len(row['brain_axes'])==3 and all(0<a<=n for a,n in
            zip(row['brain_axes'],row['shape'],strict=True)), 'Unverified slice coverage')
    return nets.integrate(base.tensor(root,row),row['ratios'])


def reduce_all(root,rows):
    arrays=[]
    log=[]
    for i,r in enumerate(rows):
        require(i==r['i'], 'Changed record order')
        if r['accepted']:
            g=grid(root,r)
            _,empty=nets.pools(g)
            log.append(dict(tensor=r['tensor'],reduced=hashlib.sha256(g.tobytes()).hexdigest(),
                            empty=empty,planes=r['brain_axes'],coverage=r['coverage']))
            arrays.append(g)
        else:
            log.append(None)
            arrays.append(None)
    return arrays,log


def offset(model,ratios):
    require(model['kind']=='J', 'Unexpected baseline')
    z=groups.logits(groups.shape_terms(ratios),model)
    require(np.isfinite(z).all(),'Nonfinite baseline')
    return z


class Bank:
    """Materialize only the two distinct sets of moments. Never normalize across people."""
    def __init__(self,rows,grids,models,device):
        self.rows=rows
        self.models=models
        self.device=device
        ids=[i for i,r in enumerate(rows) if r['accepted']]
        require(len(rows)==len(grids) and ids and set(models)==set(groups.SPLITS)
                and all(i==r['i'] and r['accepted']==(g is not None)
                        for i,(r,g) in enumerate(zip(rows,grids,strict=True))), 'Bad input bank')
        self.order={i:j for j,i in enumerate(ids)}
        self.x={}
        for k in ('Near','Set'):
            block=torch.empty(len(ids),nets.CELLS,30,dtype=torch.float32)
            for j,i in enumerate(ids):
                block[j].copy_(torch.from_numpy(nets.features(grids[i],k)))
            self.x[k]=block.to(device)
            del block
        p=torch.empty(len(ids),9,nets.CELLS,dtype=torch.float32)
        for j,i in enumerate(ids):
            p[j].copy_(torch.from_numpy(nets.pools(grids[i])[0]))
        self.pool=p.to(device)

    def batch(self,arm,indices,gain):
        require(0<len(indices)==len(gain)<=8 and len(set(indices))==len(indices)
                and all(i in self.order for i in indices), 'Invalid training indices')
        select=torch.tensor([self.order[i] for i in indices],device=self.device,dtype=torch.long)
        scale=nets.factors(gain,arm).to(self.device)
        x=self.x['Set' if arm=='Set' else 'Near'].index_select(0,select)*scale
        return x,self.pool.index_select(0,select)
