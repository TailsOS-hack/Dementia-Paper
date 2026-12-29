"""WHV-L13 training. No call to clinical classification or held-group assessment."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from cortex.study import (center_capture as capture, center_train as base,
                          center_sampling as groups, neighborhood_input as inputs,
                          neighborhood as nets)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


FOLDER = 'neighborhood-training'
SEEDS = (101, 307, 809)
EPOCHS = 36
BATCH = 8
COUNT = len(SEEDS)*len(groups.SPLITS)*len(nets.ARMS)


def version(root,device):
    require(device in ('mps','cpu'), 'Expected the specified local backend')
    return dict(version='WHV-L13', protocol=digest(nets.PLAN), mode=device,
                torch=str(torch.__version__), numpy=np.__version__, epochs=EPOCHS, batch=BATCH,
                seeds=list(SEEDS), folds=list(groups.SPLITS), arms=list(nets.ARMS),
                inputs=inputs.version(root), training=digest(Path(__file__)),
                parameters=nets.PARAMETERS, learning_rate=.003, penalty=.02)


def assignments():
    for m in groups.SPLITS:
        for seed in SEEDS:
            for arm in nets.ARMS:
                yield m,arm,seed


def key(mask,arm,seed):
    require(mask in groups.SPLITS and arm in nets.ARMS and seed in SEEDS, 'Invalid training key')
    return f'{mask}-{arm}-{seed}'


def schedule(n,mask,seed,epochs):
    """The shuffle follows L1. Gain draws have a separate stream and follow the person."""
    require(n>0 and mask in groups.SPLITS and seed in SEEDS and 0<epochs<=EPOCHS,
            'Bad training schedule')
    p = np.random.default_rng(seed+1009*mask)
    a = np.random.default_rng(seed+8191*mask)
    for epoch in range(epochs):
        order = p.permutation(n)
        rate = .003*min(1.,(epoch+1)/3)*(.08+.92*(1+math.cos(math.pi*epoch/EPOCHS))/2)
        gain = a.uniform(.85,1.15,size=n)
        yield epoch,order,rate,gain


def update_stream(h,order,gain):
    h.update(order.astype('<i8').tobytes())
    h.update(gain.astype('<f8').tobytes())


def stream(n,mask,seed,epochs=EPOCHS):
    h = hashlib.sha256()
    for _,order,_,gain in schedule(n,mask,seed,epochs):
        update_stream(h,order,gain)
    return h.hexdigest()


def initial(seed):
    torch.manual_seed(seed)
    model = nets.Correction()
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
    return model,h.hexdigest()


def fit(data,mask,arm,seed,device,epochs=EPOCHS):
    key(mask,arm,seed)
    start = time.monotonic()
    ids,y,w = base.subset(data.rows,mask,'J')
    model,init = initial(seed)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01,foreach=False,
                                  betas=(.9,.999),eps=1.e-8)
    history = []
    stream_id = hashlib.sha256()
    labels = torch.as_tensor(y,dtype=torch.float32)
    weights = torch.as_tensor(w,dtype=torch.float32)
    offsets = inputs.offset(data.models[mask], [data.rows[i]['ratios'] for i in ids])
    frozen = torch.as_tensor(offsets,dtype=torch.float32)
    for epoch,order,rate,gain in schedule(len(ids),mask,seed,epochs):
        update_stream(stream_id,order,gain)
        optimizer.param_groups[0]['lr'] = rate
        total = torch.zeros((),device=device)
        hit = torch.zeros((),device=device)
        for idx in np.array_split(order,math.ceil(len(ids)/BATCH)):
            x,p = data.batch(arm,ids[idx],gain[idx])
            target = labels[idx].to(device)
            weight = weights[idx].to(device)
            offset = frozen[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss,out = nets.objective(model,x,p,offset,target,weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.,foreach=False)
            optimizer.step()
            total += loss.detach()*len(idx)
            hit += ((out.detach()>=0)==target).sum()
        mean = total.item()/len(ids)
        require(math.isfinite(mean) and mean>=0, 'Nonfinite training loss')
        history.append([epoch+1,mean,int(hit.item())])
    model.cpu().eval()
    require(all(torch.isfinite(p).all().item() for p in model.parameters()), 'Nonfinite fit')
    return model,dict(mask=mask,kind=arm,seed=seed,device=device,history=history,
                      parameters=sum(v.numel() for v in model.parameters()),
                      indices=ids.tolist(), effective=groups.effective(w),
                      draws=stream_id.hexdigest(),init=init,seconds=time.monotonic()-start)


def load(out,name,proof):
    file,log = out/(name+'.pt'),out/(name+'.json')
    require(not file.is_symlink() and not log.is_symlink() and file.stat().st_size<2_000_000
            and log.stat().st_size<500_000 and digest(file)==proof['weights']
            and digest(log)==proof['record'], 'Changed neighborhood checkpoint')
    model = nets.Correction()
    model.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'),strict=True)
    require(all(torch.isfinite(p).all().item() for p in model.parameters()), 'Nonfinite checkpoint')
    return model.eval()


def verify_fit(out,rows,mask,arm,seed,device,epochs=EPOCHS):
    name = key(mask,arm,seed)
    path = out/(name+'.json')
    pt = out/(name+'.pt')
    require(not path.is_symlink() and not pt.is_symlink(), 'Linked training output')
    record = read(path)
    proof = dict(record=digest(path),weights=digest(pt))
    require(record['model']==proof['weights'] and record['device']==device and
            (record['mask'],record['kind'],record['seed'])==(mask,arm,seed),'Wrong checkpoint')
    indices,y,w = base.subset(rows,mask,'J')
    model,token = initial(seed)
    require(record['parameters']==sum(p.numel() for p in model.parameters())
            and record['indices']==indices.tolist() and record['init']==token
            and abs(record['effective']-groups.effective(w))<1.e-9
            and record['draws']==stream(len(y),mask,seed,epochs),'Training assignment mismatch')
    require(len(record['history'])==epochs and all(
            epoch==i and math.isfinite(cost) and cost>=0 and type(ok) is int and 0<=ok<=len(y)
            for i,(epoch,cost,ok) in enumerate(record['history'],1)), 'Invalid learning history')
    load(out,name,proof)
    return proof


def audit(root,out,rows):
    meta = read(out/'method.json')
    device = meta['mode']
    require(meta==version(root,device), 'Fit provenance changed')
    fits = {key(m,k,s):verify_fit(out,rows,m,k,s,device) for m,k,s in assignments()}
    require(len(fits)==COUNT==63 and {f.stem for f in out.glob('*.pt')}==set(fits),
            'Wrong checkpoint inventory')
    return dict(method=digest(out/'method.json'),grids=digest(out/'grids.json'),fits=fits)


def train(root,repeat,device):
    torch.set_num_threads(2)
    out = root/(FOLDER+('-repeat' if repeat else ''))
    require(not out.is_symlink() and not (out/'lock.json').exists(), 'Unsealed training run required')
    private(out)
    rows,models,_,_ = inputs.source(root,repeat)
    capture.store(out/'method.json',version(root,device))
    grids,log = inputs.reduce_all(root,rows)
    capture.store(out/'grids.json',log)
    data = inputs.Bank(rows,grids,models,device)
    del grids
    print('L13 · paired inputs ready',sum(r['accepted'] for r in rows), flush=True)
    for index,(mask,arm,seed) in enumerate(assignments(),1):
        dest = out/key(mask,arm,seed)
        if not dest.with_suffix('.json').exists():
            model,record = fit(data,mask,arm,seed,device)
            base.write_fit(dest,model,record)
            del model
            print(f"L13 · fit {index}/{COUNT} · {arm} · seed {seed} · {record['seconds']:.1f} s",
                  flush=True)
        verify_fit(out,rows,mask,arm,seed,device)
    require(inputs.source(root,repeat)[0]==rows and inputs.reduce_all(root,rows)[1]==log,
            'Upstream roster or input changed')
    capture.store(out/'complete.json',audit(root,out,rows))
    print('L13 training complete. No classification metrics computed.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--device',choices=['mps','cpu'],required=True)
    cli.add_argument('--repeat',action='store_true')
    args=cli.parse_args()
    train(args.root,args.repeat,args.device)
