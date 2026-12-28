"""Reproducible development training. This entry point cannot load a test split."""
from __future__ import annotations
import argparse
import copy
import json
import math
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from cortex import networks, geometry
from cortex.networks import ARMS, SEEDS, EPOCHS, FOLD_SEED, make_model
from cortex.study.cache import private, write_json
from cortex.study.prepare import digest, require


def split_folds(y):
    y = np.asarray(y)
    rng = np.random.default_rng(FOLD_SEED)
    folds = np.full(len(y), -1, int)
    for label in (0,1):
        group = rng.permutation(np.where(y==label)[0])
        require(len(group)>=4, 'Both classes must be in each fold')
        # Offset the class remainders to keep the four fold sizes even.
        folds[group] = (np.arange(len(group)) + label * int((y==0).sum())) % 4
    require(np.all(folds>=0), 'Unassigned role')
    return folds


def manifest(source):
    info = json.loads((source/'index.json').read_text())
    rows = info['participants']
    require(info['geometry']==digest(Path(geometry.__file__)), 'Geometry version changed')
    require(len(rows)==43 and len({r['pixel'] for r in rows})==43, 'Invalid development records')
    expected = {('train',0):11, ('train',1):21, ('val',0):4, ('val',1):7}
    require(Counter((r['split'],r['y']) for r in rows)==expected, 'Unexpected split')
    require(all(r['coverage']['brain']==r['coverage']['covered']>0 for r in rows),
            'Incomplete model coverage')
    return rows


def load_array(source, i, row):
    path = source / f'case_{i:03}.npz'
    require(row['tensor']==digest(path), 'Tensor identity mismatch.')
    return np.load(path, allow_pickle=False)


class Partition:
    def __init__(self, source, arm, subset):
        require(subset in ('train','val') and arm in ARMS, 'Invalid request.')
        self.arm = arm
        self.ids = []
        self.rows = []
        dat, valid, ratios = [],[],[]
        for i,row in enumerate(manifest(source)):
            if row['split']!=subset:
                continue
            with load_array(source,i,row) as arr:
                if arm=='N':
                    a = arr['native']
                    require(len(a) in (160,176) and row['coverage']['acquired']==len(a),
                            'Unexpected native depth')
                    dat.append(np.pad(a,((0,176-len(a)),(0,0),(0,0)))[None])
                    valid.append((np.arange(176)<len(a)).astype('f'))
                else:
                    x = arr['x']
                    dat.append(x if arm=='E' else x[:1].copy())
                ratios.append(arr['ratios'])
            self.ids.append(i)
            self.rows.append(row)
        self.x = torch.from_numpy(np.stack(dat))
        self.valid = torch.from_numpy(np.stack(valid)) if valid else None
        self.ratios = torch.from_numpy(np.stack(ratios))
        self.y = torch.tensor([r['y'] for r in self.rows],dtype=torch.float32)
        self.folds = split_folds(self.y.numpy()) if subset=='train' else None

    def batch(self, ids, device, gen=None):
        x = self.x[ids]
        if gen is not None:
            x = augment(x,self.arm,gen)
        v = self.valid[ids].to(device) if self.valid is not None else None
        return x.to(device),v,self.y[ids].to(device)


def augment(x,arm,gen):
    """Bounded rigid shifts, mirroring, intensity/noise/bias and resolution variation.

    Spatial transforms are shared over all tissue maps. Padding never enters
    a native-depth mean. Noise and bias remain restricted to occupied cells.
    """
    n,c,d,h,w = x.shape
    args = torch.rand((n,9),generator=gen)
    ramp = torch.linspace(-1,1,w)
    y = torch.empty_like(x)
    for i,r in enumerate(args):
        z = x[i]
        if r[0]<.5:
            z = z.flip(-1)
        moves = [int(r[k]*5)-2 for k in (1,2,3)]
        if arm=='N':
            moves[0]=0
        y[i] = torch.roll(z, moves, (-3,-2,-1))
    image = y[:,0]
    active = image!=0
    gain = 1 + (args[:,4]-.5)*.24
    bias = (args[:,5]-.5)*.22
    shift = (args[:,6]-.5)*.12
    sigma = args[:,7]*.035
    image.mul_(gain[:,None,None,None] + bias[:,None,None,None]*ramp)
    noise = torch.randn(image.shape,generator=gen)
    image.add_((noise*sigma[:,None,None,None] + shift[:,None,None,None])*active)
    smear = args[:,8].view(-1,1,1,1)*.32
    smoothed = (image.roll(1,-1)+image.roll(-1,-1)+image.roll(1,-2)+image.roll(-1,-2))*.25
    image.add_((smoothed-image)*smear)
    return y


def signature(source):
    return dict(version='WHV-P1',data=digest(source/'index.json'),architecture=digest(Path(networks.__file__)),
                training=digest(Path(__file__)),torch=str(torch.__version__),
                preprocessing=digest(Path(geometry.__file__)),epochs=EPOCHS,seeds=list(SEEDS))


def optimizer_for(model):
    # The anatomical readout starts at zero and has its own learning rate.
    body = [x for n,x in model.named_parameters() if not n.startswith('regional.')]
    groups = [dict(params=body, lr=.003)]
    if model.arm=='E':
        groups.append(dict(params=list(model.regional.parameters()),lr=.008))
    return torch.optim.AdamW(groups,betas=(.9,.99),weight_decay=.015,foreach=False)


def predict(model,data,ids,device='cpu'):
    model.eval()
    outputs=[]
    with torch.no_grad():
        for chunk in np.array_split(ids, math.ceil(len(ids)/4)):
            x,v,_ = data.batch(chunk,device)
            outputs.extend(model(x,v).cpu().double().tolist())
    result=np.array(outputs)
    require(np.isfinite(result).all(), 'Nonfinite model scores.')
    return result


def run_fit(data, seed, fold, device='cpu', epochs=EPOCHS):
    require(data.folds is not None,'Only training participants may be fit.')
    development = np.flatnonzero(data.folds!=fold)
    prediction = np.flatnonzero(data.folds==fold)
    require(not set(development)&set(prediction), 'Leakage between folds')
    start=time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+1009*(fold+1))
    gen = torch.Generator().manual_seed(seed+8191*(fold+1))
    model = make_model(data.arm)
    if data.arm=='E':
        model.fit_scaling(data.ratios[development])
    model.to(device)
    optim=optimizer_for(model)
    eta = [g['lr'] for g in optim.param_groups]
    npos=int(data.y[development].sum())
    weights = torch.tensor([len(development)/(2*(len(development)-npos)),
                            len(development)/(2*npos)],device=device)
    history=[]
    for epoch in range(epochs):
        scale = min(1.,(epoch+1)/3)*(.08+.92*(1+math.cos(math.pi*epoch/epochs))/2)
        for g,lr in zip(optim.param_groups,eta):
            g['lr'] = lr*scale
        model.train()
        total = torch.zeros((),device=device)
        hits = torch.zeros((),device=device)
        batches = np.array_split(rng.permutation(development), math.ceil(len(development)/4))
        for ids in batches:
            x,v,y = data.batch(ids,device,gen)
            optim.zero_grad(set_to_none=True)
            logits=model(x,v)
            loss = F.binary_cross_entropy_with_logits(logits,y,weight=weights[y.long()])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,foreach=False)
            optim.step()
            total += loss.detach()*len(ids)
            hits += ((logits.detach()>=0)==y).sum()
        avg = total.item()/len(development)
        require(math.isfinite(avg), 'Training diverged')
        history.append(dict(epoch=epoch+1,weighted_loss=avg,augmented_accuracy=hits.item()/len(development)))
    model.cpu().eval()
    # Final inference and deployment use the same CPU implementation.
    preds = predict(model, data, prediction) if len(prediction) else np.empty(0)
    train = predict(model, data, development)
    record = dict(arm=data.arm,seed=seed,fold=fold,device=device,seconds=time.monotonic()-start,
                  parameters=sum(t.numel() for t in model.parameters()),history=history,
                  training_ids=development.tolist(),excluded_ids=prediction.tolist(),
                  train_logits=train.tolist(),excluded_logits=preds.tolist())
    return model, record


def fit(source,out,arm,device):
    private(out)
    require(arm in ARMS, 'Unknown arm.')
    if device=='auto':
        device = 'mps' if arm in ('A','B','C','N') and torch.backends.mps.is_available() else 'cpu'
    require(device!='mps' or arm not in ('D','E'), 'Use CPU for 3D pooling.')
    torch.set_num_threads(4)
    fingerprint = signature(source)
    if (out/'lock.json').exists():
        raise ValueError('Already locked. Use a separate directory for a reproduction.')
    frozen = out/'method.json'
    if frozen.exists():
        require(json.loads(frozen.read_text())==fingerprint, 'Training code or data changed.')
    else:
        write_json(frozen, fingerprint)
    data = Partition(source,arm,'train')
    path = out/arm
    private(path)
    for fold in [0,1,2,3,-1]:
        for seed in SEEDS:
            base = ('refit' if fold<0 else 'fold'+str(fold))+'_'+str(seed)
            checkpoint = path/(base+'.pt')
            status = path/(base+'.json')
            if status.exists():
                record = json.loads(status.read_text())
                require(record['model_hash']==digest(checkpoint) and record['device']==device,
                        'Restart artifacts disagree.')
                continue
            model,record=run_fit(data,seed,fold,device)
            tmp = checkpoint.with_suffix('.tmp')
            torch.save(model.state_dict(),tmp)
            tmp.replace(checkpoint)
            record['model_hash'] = digest(checkpoint)
            write_json(status,record)
            print(f'{arm} {base} · {device} · completed in {record["seconds"]:.1f} s',flush=True)
    print(f'Finished {arm}. No validation inference.',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--arms',default='DEABCN')
    cli.add_argument('--device',choices=['auto','cpu','mps'],default='auto')
    args = cli.parse_args()
    for arm in args.arms:
        fit(args.source,args.out,arm,args.device)
