"""WHV-P2 additional paired and nested fits on the original training set only."""
from __future__ import annotations
import argparse
from copy import copy
from itertools import combinations
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional

from cortex import networks
from cortex.study import fit, paired_views as views
from cortex.study.cache import private,write_json
from cortex.study.freeze import verify_lock
from cortex.study.overlap import read
from cortex.study.prepare import require,digest

ARMS = networks.ARMS+('F',)
PAIRS = tuple(combinations(range(4),2))
EXTRA = tuple((k,) for k in range(4))+((),)


def omissions(arm):
    require(arm in ARMS,'Invalid model')
    return PAIRS+EXTRA if arm=='F' else PAIRS


def name(pair,seed):
    return ('omit'+''.join(map(str,pair)) if pair else 'refit')+'_'+str(seed)


def fold_number(pair):
    if pair in PAIRS:
        return 10+4*pair[0]+pair[1]
    if pair in EXTRA:
        return -1 if not pair else pair[0]
    raise ValueError('Missing split')


def split(labels,pair):
    """Mask both omitted folds in a *single* copy of the immutable partition."""
    fold = fold_number(pair)
    role = np.asarray(labels,dtype=int)
    require(role.ndim==1 and set(role)==set(range(4)),'Unexpected roles')
    omit = np.isin(role,pair)
    new = role.copy()
    new[omit] = fold
    require(np.array_equal(new==fold,omit),'Omitted fold re-entered fit')
    return new,fold


def training_variants(root,out,data):
    require(data.arm=='E' and all(r['split']=='train' for r in data.rows),'Wrong input subset')
    entries = views.inspect(root,out,'train')
    items = {(v['i'],v['view']):v for v in entries}
    prepared = []
    for label in views.TRAIN:
        values = []
        for k,i in enumerate(data.ids):
            record = items[i,label]
            if record['accepted']:
                with np.load(out/'train'/f'{label}-{i:03}.npz',allow_pickle=False) as ar:
                    values.append(torch.from_numpy(ar['x']))
            else:
                values.append(data.x[k])
        prepared.append(torch.stack(values))
    require(all(x.shape==data.x.shape and torch.isfinite(x).all() for x in prepared),
            'Invalid paired arrays')
    return prepared


def paired_loss(a,b,y,weights):
    """One label and a class-balanced objective for each matched pair."""
    first = functional.binary_cross_entropy_with_logits(a,y,reduction='none')
    second = functional.binary_cross_entropy_with_logits(b,y,reduction='none')
    return ((.5*(first+second)+.25*(a-b).square())*weights[y.long()]).mean()


def run_paired(data,variants,seed,fold,device,epochs=networks.EPOCHS):
    require(data.folds is not None and data.arm=='E' and device=='cpu' and len(variants)==2,
            'Paired fit needs training-only E and two views')
    development = np.flatnonzero(data.folds!=fold)
    prediction = np.flatnonzero(data.folds==fold)
    require(not set(development)&set(prediction),'Fold leak')
    begin = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+1009*(fold+1))
    gen = torch.Generator().manual_seed(seed+8191*(fold+1))
    twin = torch.Generator().manual_seed(seed+8191*(fold+1))
    model = networks.make_model('E')
    model.fit_scaling(data.ratios[development])
    optim = fit.optimizer_for(model)
    eta = [g['lr'] for g in optim.param_groups]
    npos = int(data.y[development].sum())
    w = torch.tensor([len(development)/(2*(len(development)-npos)),len(development)/(2*npos)])
    history = []
    for epoch in range(epochs):
        scale = min(1.,(epoch+1)/3)*(.08+.92*(1+math.cos(math.pi*epoch/epochs))/2)
        for group,lr in zip(optim.param_groups,eta):
            group['lr'] = lr*scale
        model.train()
        total = 0.
        hits = 0
        for ids in np.array_split(rng.permutation(development),math.ceil(len(development)/4)):
            x,_,y = data.batch(ids,device,gen)
            alt = fit.augment(variants[epoch%2][ids],'E',twin)
            require(torch.equal(gen.get_state(),twin.get_state()),'Mismatched augmentation stream')
            optim.zero_grad(set_to_none=True)
            a,b = model(x),model(alt)
            loss = paired_loss(a,b,y,w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,foreach=False)
            optim.step()
            total += loss.item()*len(ids)
            hits += int(((a.detach()>=0)==y).sum())
        avg = total/len(development)
        require(math.isfinite(avg),'Divergent paired fit')
        history.append(dict(epoch=epoch+1,weighted_loss=avg,augmented_accuracy=hits/len(development)))
    model.eval()
    holdout = fit.predict(model,data,prediction) if len(prediction) else np.empty(0)
    record = dict(arm='F',seed=seed,fold=fold,device=device,seconds=time.monotonic()-begin,
                  parameters=sum(p.numel() for p in model.parameters()),history=history,
                  training_ids=development.tolist(),excluded_ids=prediction.tolist(),
                  train_logits=fit.predict(model,data,development).tolist(),excluded_logits=holdout.tolist())
    return model,record


def signature(root,out,arm,device):
    require(arm in ARMS and (device=='cpu' or (device=='mps' and arm in 'ABCN')),'Unsupported device')
    return dict(version=views.VERSION,arm=arm,device=device,method=digest(Path(__file__)),
                pilot=digest(root/'run/lock.json'),training=fit.signature(root/'tensors'),
                views=digest(out/'train/index.json') if arm=='F' else None,
                transforms=digest(Path(views.__file__)))


def valid(record,pair,seed,arm,folds,file,device):
    require(record['arm']==arm and record['seed']==seed and record['fold']==fold_number(pair) and
            record['omitted']==list(pair) and record['device']==device and
            record['model_hash']==digest(file) and len(record['history'])==networks.EPOCHS,
            'Invalid training artifact')
    omit = np.isin(folds,pair)
    require(record['training_ids']==np.flatnonzero(~omit).tolist() and
            record['excluded_ids']==np.flatnonzero(omit).tolist() and
            len(record['excluded_logits'])==int(omit.sum()) and np.isfinite(record['excluded_logits']).all(),
            'Wrong held-out predictions or training rows')


def train(root,out,arm,device):
    verify_lock(root/'tensors',root/'run')
    require(not (out/'lock.json').exists(),'This study is already sealed')
    path = out/arm
    private(path)
    method = signature(root,out,arm,device)
    stamp = path/'method.json'
    if stamp.exists():
        require(read(stamp)==method,'Changed fit inputs')
    else:
        write_json(stamp,method)
    torch.set_num_threads(4)
    original = fit.Partition(root/'tensors','E' if arm=='F' else arm,'train')
    require(len(original.ids)==32 and all(r['split']=='train' for r in original.rows),'Training only')
    views_for_fit = training_variants(root,out,original) if arm=='F' else None
    for pair in omissions(arm):
        data = copy(original)
        data.folds,fold = split(original.folds,pair)
        for seed in networks.SEEDS:
            pathbase = path/name(pair,seed)
            file = pathbase.with_suffix('.pt')
            entry = pathbase.with_suffix('.json')
            if not entry.exists():
                if arm=='F':
                    model,record = run_paired(data,views_for_fit,seed,fold,device)
                else:
                    model,record = fit.run_fit(data,seed,fold,device)
                tmp = file.with_suffix('.tmp')
                torch.save(model.state_dict(),tmp)
                tmp.replace(file)
                record.update(model_hash=digest(file),omitted=list(pair))
                write_json(entry,record)
                print(f'Nested {arm} · {pathbase.name} · {record["seconds"]:.1f} s',flush=True)
            valid(read(entry),pair,seed,arm,original.folds,file,device)
    require(read(stamp)==signature(root,out,arm,device),'Method changed during training')
    print(f'Finished {arm}. No validation or assessment inference.',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--arms',required=True)
    cli.add_argument('--device',choices=['mps','cpu'],required=True)
    args = cli.parse_args()
    require(len(set(args.arms))==len(args.arms) and set(args.arms)<=set(ARMS),'Invalid models')
    for model_name in args.arms:
        train(args.root,args.out,model_name,args.device)
