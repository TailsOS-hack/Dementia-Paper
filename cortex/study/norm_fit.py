"""Shared WHV-G1 and WHV-I1 training loop with separate locks.

G and H use one auxiliary direction from Basel. I and J use directional
constraints on five transformed measurements, never a reference cohort.
Only development training participants and paired training views enter.
"""
from __future__ import annotations
import argparse
from copy import copy
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from cortex import networks
from cortex.study import fit,norm_prepare,paired_fit as base,paired_seal,structure
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest

VERSION = 'WHV-G1'
ARMS = ('G','H')
ALL = (*ARMS,*structure.KINDS)
COEFFICIENT = .25
SPLITS = base.omissions('F')


def response(model,slope):
    """Uncalibrated regional logit change for one reference decade."""
    require(model.arm=='E' and slope.shape==model.spread.shape==(8,) and
            torch.isfinite(slope).all() and torch.all(model.spread>0),'Invalid age direction')
    return torch.dot(model.regional.weight[0],slope/model.spread)


def run(data,arm,variants,seed,fold,decade,epochs=networks.EPOCHS):
    require(data.folds is not None and data.arm=='E' and arm in ALL and
            (decade is not None)==(arm in ARMS) and
            ((arm!='H' and variants is not None and len(variants)==2) or
             (arm=='H' and variants is None)), 'Invalid fitting inputs')
    development = np.flatnonzero(data.folds!=fold)
    prediction = np.flatnonzero(data.folds==fold)
    require(not set(development)&set(prediction),'Fold leak')
    slope = torch.as_tensor(decade,dtype=torch.float32) if arm in ARMS else None
    begin = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+1009*(fold+1))
    gen = torch.Generator().manual_seed(seed+8191*(fold+1))
    twin = torch.Generator().manual_seed(seed+8191*(fold+1))
    model = networks.make_model('E') if arm in ARMS else structure.Constrained(arm)
    model.fit_scaling(data.ratios[development])
    optim = fit.optimizer_for(model)
    eta = [g['lr'] for g in optim.param_groups]
    n = len(development)
    npos = int(data.y[development].sum())
    require(0<npos<n,'One class absent')
    weights = torch.tensor([n/(2*(n-npos)),n/(2*npos)])
    history = []
    for epoch in range(epochs):
        scale = min(1.,(epoch+1)/3)*(.08+.92*(1+math.cos(math.pi*epoch/epochs))/2)
        for group,lr in zip(optim.param_groups,eta):
            group['lr'] = lr*scale
        model.train()
        total = penalty = 0.
        hits = 0
        for ids in np.array_split(rng.permutation(development),math.ceil(n/4)):
            x,v,y = data.batch(ids,'cpu',gen)
            require(v is None,'Unexpected mask')
            optim.zero_grad(set_to_none=True)
            a = model(x)
            if arm!='H':
                alt = fit.augment(variants[epoch%2][ids],'E',twin)
                require(torch.equal(gen.get_state(),twin.get_state()),'Unmatched views')
                main = base.paired_loss(a,model(alt),y,weights)
            else:
                main = F.binary_cross_entropy_with_logits(a,y,weight=weights[y.long()])
            extra = (COEFFICIENT*response(model,slope).square() if arm in ARMS
                     else main.new_zeros(()))
            loss = main+extra
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,foreach=False)
            optim.step()
            if arm in structure.KINDS:
                model.project()
            total += loss.item()*len(ids)
            penalty += extra.item()*len(ids)
            hits += int(((a.detach()>=0)==y).sum())
        require(math.isfinite(total),'Divergent fit')
        history.append(dict(epoch=epoch+1,weighted_loss=total/n,penalty=penalty/n,
                            augmented_accuracy=hits/n))
    model.eval()
    holdout = fit.predict(model,data,prediction) if len(prediction) else np.empty(0)
    record = dict(arm=arm,seed=seed,fold=fold,device='cpu',seconds=time.monotonic()-begin,
                  parameters=sum(p.numel() for p in model.parameters()),history=history,
                  training_ids=development.tolist(),excluded_ids=prediction.tolist(),
                  train_logits=fit.predict(model,data,development).tolist(),excluded_logits=holdout.tolist(),
                  response=float(response(model,slope).detach()) if arm in ARMS else None)
    return model,record


def signature(root,arm):
    require(arm in ALL,'Invalid fit')
    if arm in structure.KINDS:
        return dict(arm=arm,version='WHV-I1',method=digest(Path(__file__)),
                    architecture=digest(Path(structure.__file__)),p2=digest(root/'p2/lock.json'),
                    plan=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/structure-training.md'),
                    original=base.signature(root,root/'p2','F','cpu'))
    return dict(arm=arm,version=VERSION,coefficient=COEFFICIENT,method=digest(Path(__file__)),
                p2=digest(root/'p2/lock.json'),reference=digest(root/'norm/reference/reference.json'),
                plan=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/age-training.md'),
                original=base.signature(root,root/'p2','F' if arm=='G' else 'E','cpu'))


def train(root,arm):
    directory = root/('g1' if arm in ARMS else 'i1')
    require(arm in ALL and not (directory/'lock.json').exists(),'Invalid arm or locked study')
    paired_seal.verify(root,root/'p2')
    decade = norm_prepare.verify(root) if arm in ARMS else None
    folder = directory/arm
    private(folder)
    method = signature(root,arm)
    stamp = folder/'method.json'
    if stamp.exists():
        require(read(stamp)==method,'Training recipe changed')
    else:
        write_json(stamp,method)
    torch.set_num_threads(4)
    original = fit.Partition(root/'tensors','E','train')
    require(len(original.ids)==32 and all(r['split']=='train' for r in original.rows),'Training only')
    variants = base.training_variants(root,root/'p2',original) if arm!='H' else None
    for pair in SPLITS:
        data = copy(original)
        data.folds,fold = base.split(original.folds,pair)
        for seed in networks.SEEDS:
            path = folder/base.name(pair,seed)
            file = path.with_suffix('.pt')
            entry = path.with_suffix('.json')
            if not entry.exists():
                model,record = run(data,arm,variants,seed,fold,decade)
                tmp = file.with_suffix('.tmp')
                torch.save(model.state_dict(),tmp)
                tmp.replace(file)
                record.update(model_hash=digest(file),omitted=list(pair))
                write_json(entry,record)
                print(f'{directory.name} · {arm} · {path.name} · {record["seconds"]:.1f} s',flush=True)
            base.valid(read(entry),pair,seed,arm,original.folds,file,'cpu')
    require(read(stamp)==signature(root,arm),'Method changed during training')
    print(f'Finished {arm}. No stress assessment, validation or transfer inference.',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--study',choices=('g1','i1'),required=True)
    args = cli.parse_args()
    for a in (ARMS if args.study=='g1' else structure.KINDS):
        train(args.root,a)
