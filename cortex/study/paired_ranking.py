"""WHV-P3. Matched leave-pair-out ranking, training participants only.

There are 32 people and 231 comparisons. This module never uses the 11
historical validation volumes or treats the pairs as independent observations.
"""
from __future__ import annotations
import argparse
from copy import copy
from pathlib import Path
import itertools

import numpy as np
import torch

from cortex import networks
from cortex.study import fit, freeze, statistics
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

ARMS = ('A','B')
N = 32


def pairs(y):
    y = np.asarray(y)
    require(y.ndim==1 and set(y)=={0,1},'Need AD and CN labels')
    ids = list(itertools.product(np.flatnonzero(y==1),np.flatnonzero(y==0)))
    perm = np.random.default_rng(57031).permutation(len(ids))
    return [tuple(map(int,ids[k])) for k in perm]


def assign(y,pair):
    """Labels only define opposite-class eligibility. Training sees neither member."""
    y = np.asarray(y)
    a,b = pair
    require(y.shape==(N,) and set(y)=={0,1} and sum(y)==21 and
            all(type(z) is int and 0<=z<N for z in pair) and y[a]==1 and y[b]==0,
            'Wrong held-out pair')
    low,high = sorted(pair)
    tag = 100+N*low+high
    split = np.full(N,-1,dtype=int)
    split[[low,high]] = tag
    return split,tag


def validate(row,y,pair,arm,seed,weights,device):
    split,tag = assign(y,pair)
    require(arm in ARMS and seed in networks.SEEDS and
            (row['arm'],row['fold'],row['seed'],row['device'])==(arm,tag,seed,device),
            'Unexpected fit identity')
    require(row['training_ids']==np.flatnonzero(split!=tag).tolist() and
            row['excluded_ids']==np.flatnonzero(split==tag).tolist() and
            len(row['train_logits'])==30 and len(row['excluded_logits'])==2 and
            np.isfinite(row['train_logits']+row['excluded_logits']).all(),
            'Leak or changed prediction roster')
    h = row['history']
    require([item['epoch'] for item in h]==list(range(1,networks.EPOCHS+1)) and
            all(0<=item['augmented_accuracy']<=1 and 0<=item['weighted_loss']<np.inf for item in h)
            and row['model_hash']==digest(weights),'Invalid checkpoint or training history')


def aligned(row,pair,actual=None):
    """Stored excluded logits follow ascending index, which can put the control first."""
    ids = row['excluded_ids']
    v = np.asarray(row['excluded_logits'] if actual is None else actual,dtype=float)
    require(sorted(pair)==ids and v.shape==(2,) and np.isfinite(v).all(),'Invalid paired scores')
    return v[[ids.index(k) for k in pair]]


def signature(root,device):
    summary = freeze.verify_lock(root/'tensors',root/'run')
    proof = digest(root/'run/lock.json')
    require((root/'selection.sha256').read_text().strip()==proof and
            summary['candidate']=='E' and device in ('cpu','mps'),'Invalid input lock')
    return dict(study='WHV-P3',pilot=proof,method=digest(Path(__file__)),device=device,
                inputs=fit.signature(root/'tensors'),numpy=str(np.__version__),
                freeze=digest(Path(freeze.__file__)),statistics=digest(Path(statistics.__file__)))


def setup(root,device):
    out = root/'paired-ranking'
    private(out)
    method = signature(root,device)
    meta = out/'method.json'
    if meta.exists():
        require(read(meta)==method,'Do not mix training configurations')
    else:
        write_json(meta,method)
    t = root/'tensors'
    data = {arm:fit.Partition(t,arm,'train') for arm in ARMS}
    require(data['A'].ids==data['B'].ids and torch.equal(data['A'].x,data['B'].x) and
            torch.equal(data['A'].y,data['B'].y),'Participant or volume mismatch')
    y = data['A'].y.numpy().astype(int)
    require(len(pairs(y))==231 and len(set(data['A'].ids))==N and
            all(r['split']=='train' for r in data['A'].rows),'Wrong P1 partition')
    return out,data,y


def stem(out,k,arm,seed):
    return out/f'{k:03}_{arm}_{seed}'


def train(root,device):
    out,data,y = setup(root,device)
    require(not (out/'summary.json').exists(),'Results are already sealed')
    for k,pair in enumerate(pairs(y)):
        split,tag = assign(y,pair)
        for seed,arm in itertools.product(networks.SEEDS,ARMS):
            name = stem(out,k,arm,seed)
            weights,record = name.with_suffix('.pt'),name.with_suffix('.json')
            if not record.is_file():
                fold = copy(data[arm])
                fold.folds = split.copy()
                model,row = fit.run_fit(fold,seed,tag,device)
                temp = name.with_suffix('.tmp')
                torch.save(model.state_dict(),temp)
                temp.replace(weights)
                row['model_hash'] = digest(weights)
                write_json(record,row)
                print(f'P3 · pair {k+1}/231 · {arm} seed {seed} · {row["seconds"]:.1f} s',flush=True)
                del model
            validate(read(record),y,pair,arm,seed,weights,device)
    require(signature(root,device)==read(out/'method.json'),'Method changed during training')
    print('All paired fits saved. No historical validation records used.',flush=True)


def replay(out,k,arm,seed,data,y,pair,device):
    name = stem(out,k,arm,seed)
    weights,record = name.with_suffix('.pt'),name.with_suffix('.json')
    row = read(record)
    validate(row,y,pair,arm,seed,weights,device)
    model = networks.make_model(arm)
    model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'),strict=True)
    actual = fit.predict(model,data,np.array(row['excluded_ids']))
    recorded = aligned(row,pair)
    require(np.array_equal(recorded,aligned(row,pair,actual)),'CPU replay changed held-out logits')
    return recorded,[digest(record),row['model_hash']]


def vote(logits):
    t = np.asarray(logits,dtype=float)
    require(t.ndim>0 and t.shape[-1]==2 and np.isfinite(t).all(),'Invalid score matrix')
    return .5*(1.+np.sign(t[...,0]-t[...,1]))


def resample(shape,draws=10000):
    require(len(shape)==2 and min(shape)>=2 and type(draws) is int and draws>0,
            'Insufficient resampling units')
    rng = np.random.default_rng(57032)
    return tuple(rng.integers(0,n,(draws,n)) for n in shape)


def describe(z,draws):
    """Resample rows and columns jointly across arms. All fitted scores stay fixed."""
    z = np.asarray(z,dtype=float)
    a,b = draws
    require(z.ndim==2 and np.isfinite(z).all() and min(z.shape)>=2 and a.ndim==b.ndim==2 and
            a.shape[0]==b.shape[0]>0 and (a.shape[1],b.shape[1])==z.shape and
            all(np.issubdtype(g.dtype,np.integer) and 0<=g.min() and g.max()<g.shape[1]
                for g in (a,b)),'Invalid crossed sample')
    samples = z[a[:,:,None],b[:,None,:]].mean((1,2))
    drop = [(z.sum()-z.sum(i))/(z.size-z.shape[i]) for i in range(2)]
    return dict(estimate=float(z.mean()),interval=np.quantile(samples,[.025,.975]).tolist(),
                omitted_range=[float(np.min(np.concatenate(drop))),float(np.max(np.concatenate(drop)))])


def summarize(votes,draws=10000):
    require(set(votes)==set(ARMS+freeze.CONTROLS),'Missing comparison arm')
    sizes = {v.shape[:2] for v in votes.values()}
    require(len(sizes)==1,'Unpaired participants')
    shape = sizes.pop()
    indices = resample(shape,draws)
    results,overall = {},{}
    for arm,values in votes.items():
        neural = arm in ARMS
        require(values.shape==shape+((len(networks.SEEDS),2) if neural else (2,)),
                'Incomplete comparison grid')
        v = vote(values)
        ranked = overall[arm] = vote(values.mean(2)) if neural else v
        row = dict(**describe(ranked,indices),ties=int((ranked==.5).sum()),
                   concordant=int((ranked==1).sum()),discordant=int((ranked==0).sum()))
        if neural:
            row.update(per_seed=v.mean((0,1)).tolist(),disagree=int((np.ptp(v,axis=2)>0).sum()))
        results[arm] = row
    d = overall['B']-overall['A']
    return dict(models=results,contrast=dict(**describe(d,indices),B_better=int((d>0).sum()),
                A_better=int((d<0).sum()),equal=int((d==0).sum()),
                per_seed=(vote(votes['B'])-vote(votes['A'])).mean((0,1)).tolist()),
                people=sum(shape),pairs=d.size,draws=draws)


def controls(x,y,pair):
    split,tag = assign(y,pair)
    mask = split!=tag
    fitted = freeze.fit_control(x[mask],y[mask])
    return freeze.control_logits(x[list(pair)],fitted)


def report(root,device):
    out,data,y = setup(root,device)
    roster = fit.manifest(root/'tensors')
    features = freeze.features(root/'tensors',roster,'train')
    coords = [{v:i for i,v in enumerate(np.flatnonzero(y==label))} for label in [1,0]]
    shape = tuple(map(len,coords))
    require(shape==(21,11),'Class totals differ')
    votes = {k:np.full(shape+((3,2) if k in ARMS else (2,)),np.nan) for k in ARMS+freeze.CONTROLS}
    hashes = {}
    for k,pair in enumerate(pairs(y)):
        a,b = (d[v] for d,v in zip(coords,pair,strict=True))
        for name,arr in votes.items():
            require(np.isnan(arr[a,b]).all(),'Duplicate pair')
            if name in ARMS:
                for j,seed in enumerate(networks.SEEDS):
                    item,proof = replay(out,k,name,seed,data[name],y,pair,device)
                    arr[a,b,j] = item
                    hashes[stem(out,k,name,seed).name] = proof
            else:
                arr[a,b] = controls(features[name],y,pair)
        if (k+1)%20==0:
            print(f'P3 replay and controls · {k+1}/231',flush=True)
    require(len(hashes)==1386 and signature(root,device)==read(out/'method.json'),'Incomplete verification')
    results = summarize(votes)
    for key,doc in [('proof',hashes),('summary',dict(method=digest(out/'method.json'),
                     proof=None,summary=results))]:
        if key=='summary':
            doc['proof'] = digest(out/'proof.json')
        path = out/(key+'.json')
        if path.exists():
            require(read(path)==doc,'Prior report disagrees')
        else:
            write_json(path,doc)
    print('Verified all 231 pairs and 1,386 checkpoint replays. There are 32 people.',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('train','report'))
    cli.add_argument('root',type=Path)
    cli.add_argument('--device',choices=('cpu','mps'),default='mps')
    args = cli.parse_args()
    torch.set_num_threads(4)
    (train if args.mode=='train' else report)(args.root,args.device)
