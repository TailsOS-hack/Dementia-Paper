"""WHV-P4. Matched comparisons of the 3D model after excluding both people."""
from __future__ import annotations
from copy import copy
from pathlib import Path
import argparse

import numpy as np
import torch

from cortex import networks
from cortex.study import fit, freeze, matching_bounds as matching, paired_ranking as p3
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import require, digest


def store_once(path,doc):
    if path.exists():
        require(read(path)==doc,'Record differs from a previous run')
    else:
        write_json(path,doc)


def method(root):
    return dict(study='WHV-P4',p1_p3=p3.signature(root,'cpu'),threads=torch.get_num_threads(),
                code=digest(Path(__file__)),bounds=digest(Path(matching.__file__)),
                ages=[0,2,5],seeds=list(networks.SEEDS),expected_pairs=48)


def design(data):
    require(data.arm=='E' and len(set(data.ids))==32 and len(data.rows)==32,
            'Participant order or architecture changed')
    y = data.y.numpy().astype(int)
    require(np.array_equal(y,[r['y'] for r in data.rows]) and y.sum()==21,'Labels differ')
    (a,b),gap = matching.metadata(data.rows)
    coords = {(int(u),int(v)):(i,j) for i,u in enumerate(a) for j,v in enumerate(b)
              if gap[i,j]>=0}
    work = [(k,pair,*coords[pair]) for k,pair in enumerate(p3.pairs(y)) if pair in coords]
    require(len(work)==len(coords)==48 and len({p for _,p,_,_ in work})==48 and
            [int(((gap>=0)&(gap<=d)).sum()) for d in [0,2,5]]==[11,26,48],
            'Matched roster differs from the specified design')
    return work,gap,y


def setup(root):
    path = root/'matched-ranking'
    private(path)
    require(torch.get_num_threads()==4,'Use the original four CPU threads')
    spec = method(root)
    data = fit.Partition(root/'tensors','E','train')
    work,gap,y = design(data)
    store_once(path/'method.json',spec)
    return path,data,work,gap,y


def validate(row,y,pair,seed,weights):
    split,tag = p3.assign(y,pair)
    require((row['fold'],row['seed'],row['arm'],row['device'])==(tag,seed,'E','cpu') and
            seed in networks.SEEDS and row['model_hash']==digest(weights) and
            row['training_ids']==np.flatnonzero(split!=tag).tolist() and
            row['excluded_ids']==np.flatnonzero(split==tag).tolist() and
            np.shape(row['train_logits'])==(30,) and np.shape(row['excluded_logits'])==(2,)
            and np.isfinite(row['train_logits']+row['excluded_logits']).all(),
            'Invalid matched training record or omission')
    h = row['history']
    require([r['epoch'] for r in h]==list(range(1,networks.EPOCHS+1)) and
            all(0<=r['weighted_loss']<np.inf and 0<=r['augmented_accuracy']<=1 for r in h),
            'Invalid matched history')


def train(root):
    path,data,work,gap,y = setup(root)
    require(not (path/'summary.json').exists() and not (path/'proof.json').exists(),
            'Matched training already sealed')
    for n,(k,pair,_,_) in enumerate(work,1):
        split,tag = p3.assign(y,pair)
        for seed in networks.SEEDS:
            base = p3.stem(path,k,'E',seed)
            weights,record = base.with_suffix('.pt'),base.with_suffix('.json')
            if not record.is_file():
                fold = copy(data)
                fold.folds = split.copy()
                model,row = fit.run_fit(fold,seed,tag,'cpu')
                temp = base.with_suffix('.tmp')
                torch.save(model.state_dict(),temp)
                temp.replace(weights)
                row['model_hash'] = digest(weights)
                write_json(record,row)
                print(f'P4 · matched pair {n}/48 · E seed {seed} · {row["seconds"]:.1f} s',flush=True)
                del model
            validate(read(record),y,pair,seed,weights)
    require(method(root)==read(path/'method.json'),'Training method changed')
    print('Completed 144 matched fits on the original training split.',flush=True)


@torch.no_grad()
def components(model,x):
    """Read out the two parts of the same fitted network, with no further fit."""
    require(not model.training and model.arm=='E' and x.ndim==5 and x.shape[:2]==(2,10),
            'Expected a pair of full E tensors in evaluation mode')
    raw,tensor = model(x,capture=True)
    avg = tensor.mean((2,3,4))
    spatial = model.fc(avg[:,:networks.WIDTH]).flatten()
    region = model.regional((avg[:,networks.WIDTH:]-model.centre)/model.spread).flatten()
    require(torch.equal(raw,spatial+region) and torch.isfinite(raw).all() and
            torch.isfinite(region).all() and torch.isfinite(spatial).all(),
            'Raw logit decomposition changed')
    return {k:v.double().numpy() for k,v in zip(('E','regional_only','spatial_only'),
                                               (raw,region,spatial),strict=True)}


def replay(path,k,pair,seed,data,y):
    base = p3.stem(path,k,'E',seed)
    weights,record = base.with_suffix('.pt'),base.with_suffix('.json')
    row = read(record)
    validate(row,y,pair,seed,weights)
    model = networks.make_model('E')
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    model.eval()
    ids = np.array(row['training_ids'])
    train = data.ratios[ids]
    require(torch.equal(model.centre,train.mean(0)) and
            torch.equal(model.spread,train.std(0,unbiased=False).clamp_min(.0001)),
            'Scaling includes wrong participants')
    x = data.batch(np.array(row['excluded_ids']),'cpu')[0]
    pred = {name:p3.aligned(row,pair,v) for name,v in components(model,x).items()}
    require(np.array_equal(pred['E'],p3.aligned(row,pair)),'Held-out paired logits differ')
    return pred,[digest(record),row['model_hash']]


def verified_p3(root):
    directory = root/'paired-ranking'
    info = read(directory/'method.json')
    report = read(directory/'summary.json')
    proof = read(directory/'proof.json')
    require(info==p3.signature(root,info['device']) and
            report['method']==digest(directory/'method.json') and
            report['proof']==digest(directory/'proof.json') and len(proof)==1386 and
            report['summary']['pairs']==231,'P3 must finish and verify first')
    return directory,info['device'],proof


def report(root):
    path,data,work,gap,y = setup(root)
    previous,device,checks = verified_p3(root)
    arrays = {arm:fit.Partition(root/'tensors',arm,'train') for arm in p3.ARMS}
    require(all(d.ids==data.ids and torch.equal(data.x[:,:1],d.x) and torch.equal(data.y,d.y)
                for d in arrays.values()),'Axial inputs do not match E')
    controls = freeze.features(root/'tensors',fit.manifest(root/'tensors'),'train')
    names = p3.ARMS+freeze.CONTROLS+('E','regional_only','spatial_only')
    votes = {name:np.full(gap.shape,np.nan) for name in names}
    proof = {}
    for k,pair,i,j in work:
        grouped = {arm:[] for arm in p3.ARMS+('E','regional_only','spatial_only')}
        for seed in networks.SEEDS:
            pred,receipt = replay(path,k,pair,seed,data,y)
            proof[p3.stem(path,k,'E',seed).name] = receipt
            for name,t in pred.items():
                grouped[name].append(t)
            for arm in p3.ARMS:
                logits,verified = p3.replay(previous,k,arm,seed,arrays[arm],y,pair,device)
                require(verified==checks[p3.stem(previous,k,arm,seed).name],'P3 receipt mismatch')
                grouped[arm].append(logits)
        for name,values in grouped.items():
            votes[name][i,j] = p3.vote(np.mean(values,axis=0))
        for name,v in controls.items():
            votes[name][i,j] = p3.vote(p3.controls(v,y,pair))
    require(len(proof)==144 and method(root)==read(path/'method.json') and
            verified_p3(root)==(previous,device,checks),'Incomplete or changed evidence')
    summary = matching.summarize(gap,votes)
    for d,(n,wide,narrow,cost) in enumerate([(7,8,8,0),(9,480,8,2),(10,237600,24,9)]):
        row = summary['groups'][('0','2','5')[d]]
        require((row['closest']['size'],row['all_largest']['assignments'],
                row['closest']['assignments'],row['closest']['minimum_distance'])==
                (n,wide,narrow,cost),'Matching assignment count changed')
    store_once(path/'proof.json',proof)
    store_once(path/'summary.json',dict(method=digest(path/'method.json'),
               proof=digest(path/'proof.json'),p3=digest(previous/'summary.json'),summary=summary))
    print('Matched analysis complete. 48 linked comparisons of 30 training participants.',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['train','report'])
    cli.add_argument('root',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(4)
    (train if args.mode=='train' else report)(args.root)
