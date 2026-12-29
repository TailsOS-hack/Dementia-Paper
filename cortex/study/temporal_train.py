"""WHV-L11 training. No call to clinical classification or held-group assessment."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from cortex.study import (center_capture as capture, center_train as base,
                          center_sampling as groups, temporal_input as inputs,
                          temporal_network as nets, temporal_cells as cells)
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


FOLDER = 'temporal-training'
SEEDS = (101, 307, 809)
EPOCHS = 36
BATCH = 8
COUNT = len(SEEDS)*len(groups.SPLITS)*len(cells.ARMS)


def version(root,device):
    require(device in ('mps','cpu'), 'Expected the specified local backend')
    return dict(version='WHV-L11', protocol=digest(inputs.PLAN), mode=device,
                torch=str(torch.__version__), numpy=np.__version__, epochs=EPOCHS, batch=BATCH,
                seeds=list(SEEDS), folds=list(groups.SPLITS), arms=list(cells.ARMS),
                inputs=digest(root/inputs.FOLDER/'index.json'), training=digest(Path(__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in (inputs,nets,cells,base,groups)})


def assignments():
    for m in groups.SPLITS:
        for seed in SEEDS:
            for arm in cells.ARMS:
                yield m,arm,seed


def key(mask,arm,seed):
    require(mask in groups.SPLITS and arm in cells.ARMS and seed in SEEDS, 'Invalid training key')
    return f'{mask}-{arm}-{seed}'


class Inputs:
    def __init__(self,rows,arrays):
        self.rows = rows
        require(len(rows) == len(arrays) and all(
                i == r['i'] and r['accepted'] == (a is not None)
                for i,(r,a) in enumerate(zip(rows,arrays,strict=True))), 'Invalid input roster')
        self.x = {arm:torch.zeros((len(rows),*cells.SHAPE),dtype=torch.float32)
                  for arm in cells.ARMS}
        for i,a in enumerate(arrays):
            if a is not None:
                for arm in cells.ARMS:
                    self.x[arm][i].copy_(torch.from_numpy(cells.representation(a,arm)))

    def batch(self,arm,indices,jitter):
        require(arm in cells.ARMS and 0 < len(indices) <= BATCH and len(set(indices)) == len(indices)
                and all(0<=i<len(self.rows) and self.rows[i]['accepted'] for i in indices),
                'Unusable training participant')
        return nets.jitter(self.x[arm][indices],jitter)


def schedule(n,mask,seed,epochs):
    """One shift per person. Dropout, jitter and order agree for both fits."""
    require(n>0 and mask in groups.SPLITS and seed in SEEDS and 0<epochs<=EPOCHS,
            'Bad training schedule')
    p = np.random.default_rng(seed+1009*mask)
    a = np.random.default_rng(seed+8191*mask)
    for epoch in range(epochs):
        order = p.permutation(n)
        rate = .002*min(1.,(epoch+1)/3)*(.08+.92*(1+math.cos(math.pi*epoch/EPOCHS))/2)
        shifts = a.integers(-1,2,(n,3),dtype=np.int8)
        keep = a.random((n,nets.CHANNELS)) < .8
        yield epoch,order,rate,shifts,keep


def update_stream(h,order,shifts,keep):
    for x in (order.astype('<i8'),shifts,keep):
        h.update(x.tobytes(order='C'))


def stream(n,mask,seed,epochs=EPOCHS):
    h = hashlib.sha256()
    for _,order,_,shifts,keep in schedule(n,mask,seed,epochs):
        update_stream(h,order,shifts,keep)
    return h.hexdigest()


def initial(seed):
    torch.manual_seed(seed)
    model = nets.Bilateral()
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
    return model,h.hexdigest()


def fit(data,mask,arm,seed,device,epochs=EPOCHS):
    key(mask,arm,seed)
    start = time.monotonic()
    ids,y,w = base.subset(data.rows,mask,'V')
    model,init = initial(seed)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01,foreach=False)
    history = []
    stream_id = hashlib.sha256()
    labels = torch.as_tensor(y,dtype=torch.float32)
    weights = torch.as_tensor(w,dtype=torch.float32)
    for epoch,order,rate,jitter,keep in schedule(len(ids),mask,seed,epochs):
        update_stream(stream_id,order,jitter,keep)
        optimizer.param_groups[0]['lr'] = rate
        total = torch.zeros((),device=device)
        hit = torch.zeros((),device=device)
        for i in range(0,len(order),BATCH):
            idx = order[i:i+BATCH]
            x = data.batch(arm,ids[idx],jitter[idx].tolist()).to(device)
            target = labels[idx].to(device)
            weight = weights[idx].to(device)
            active = torch.from_numpy(keep[idx]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss,out = nets.objective(model,x,target,weight,active)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,foreach=False)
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
            and digest(log)==proof['record'], 'Changed temporal checkpoint')
    model = nets.Bilateral()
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
    indices,y,w = base.subset(rows,mask,'V')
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
    require(len(fits)==COUNT==42 and {f.stem for f in out.glob('*.pt')}==set(fits),
            'Wrong checkpoint inventory')
    return dict(method=digest(out/'method.json'),fits=fits)


def train(root,repeat,device):
    torch.set_num_threads(2)
    out = root/(FOLDER+('-repeat' if repeat else ''))
    require(not out.is_symlink() and not (out/'lock.json').exists(), 'Unsealed training run required')
    private(out)
    rows,features,_ = inputs.verify(root)
    capture.store(out/'method.json',version(root,device))
    data = Inputs(rows,features)
    print('L11 · paired inputs ready',sum(r['accepted'] for r in rows), flush=True)
    for index,(mask,arm,seed) in enumerate(assignments(),1):
        dest = out/key(mask,arm,seed)
        if not dest.with_suffix('.json').exists():
            model,record = fit(data,mask,arm,seed,device)
            base.write_fit(dest,model,record)
            del model
            print(f"L11 · fit {index}/{COUNT} · {arm} · seed {seed} · {record['seconds']:.1f} s",
                  flush=True)
        verify_fit(out,rows,mask,arm,seed,device)
    require(inputs.verify(root)[0]==rows, 'Upstream roster changed')
    capture.store(out/'complete.json',audit(root,out,rows))
    print('L11 training complete. No classification metrics computed.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--device',choices=['mps','cpu'],required=True)
    cli.add_argument('--repeat',action='store_true')
    args=cli.parse_args()
    train(args.root,args.repeat,args.device)
