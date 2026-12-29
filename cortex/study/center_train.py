"""WHV-L1 seven group fits per model. No interpretation or omitted-group scores here."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from cortex import networks
from cortex.study import brainlat_prepare as prep, center_sampling as designs
from cortex.study import center_networks as nets, fit, structure
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


FOLDER='center-training'
DOC=Path(__file__).resolve().parents[2]/'docs/whole-volume/center-training.md'
N_FITS=len(designs.SPLITS)*len(nets.SEEDS)*len(nets.ARMS)


def method(root,device):
    require(device in ('cpu','mps'),'Invalid compute device')
    return dict(version=prep.VERSION,device=device,torch=str(torch.__version__),numpy=str(np.__version__),
                study=digest(DOC),roster=digest(root/prep.INPUT/'index.json'),code=digest(Path(__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in
                         (prep,nets,designs,fit,structure,networks)},epochs=nets.EPOCHS,
                batch=nets.BATCH,seeds=list(nets.SEEDS),splits=list(designs.SPLITS))


def tensor(root,row):
    require(row['accepted'],'No input for unsuccessful case')
    f=root/prep.INPUT/f"{row['i']:03}.npy"
    require(not f.is_symlink() and f.stat().st_size<11_000_000 and
            digest(f)==row['tensor'],'Input digest changed')
    data=np.load(f,allow_pickle=False)
    require(data.shape==(10,64,64,64) and data.dtype==np.float32 and np.isfinite(data).all(),
            'Malformed training tensor')
    return data


def empty_margin(values,pad):
    for k in range(-3,0):
        if values.narrow(k,0,pad).count_nonzero() or values.narrow(k,values.shape[k]-pad,pad).count_nonzero():
            return False
    return True


class Data:
    """Fixed, per-image averaging only. No fitting or standardization in this step."""
    def __init__(self,root,records):
        self.records=records
        self.features=[]
        n=len(records)
        self.stack=torch.empty((n,1,64,64,64))
        self.cube=torch.empty((n,10,32,32,32))
        self.valid=np.zeros(n,bool)
        for i,row in enumerate(records):
            require(row['i']==i,'Wrong training order')
            a=None
            if row['accepted']:
                a=tensor(root,row)
                self.include(i,torch.from_numpy(a))
            self.features.append(designs.features(row,a))

    def include(self,i,x):
        require(not self.valid[i] and self.records[i]['accepted'] and torch.isfinite(x).all(),
                'Unverified input')
        require(empty_margin(x,4),'No padding for augmentation')
        self.stack[i].copy_(x[:1])
        self.cube[i].copy_(nets.reduce_input(x[None],'E')[0])
        require(empty_margin(self.cube[i],2),'Averaging lost padding')
        self.valid[i]=True

    def batch(self,indices,arm,device,rng):
        require(arm in nets.ARMS and np.all(self.valid[indices]),'Ineligible training index')
        arrays=self.cube if arm in ('E','V') else self.stack
        data=arrays.index_select(0,torch.as_tensor(indices,dtype=torch.long))
        return nets.augment(data,arm,rng).to(device)


def subset(records,mask,kind):
    ids=designs.partition(records,mask)
    y,center,age=designs.parameters(records,ids)
    weights=designs.weight(y,center,age,kind in designs.AGE_WEIGHTED)
    return ids,y,weights


def setup(kind,records,ids,seed):
    require(kind in nets.ARMS and seed in nets.SEEDS,'Incorrect model key')
    torch.manual_seed(seed)
    model=nets.model(kind)
    if kind in ('E','V'):
        ratios=torch.tensor([records[i]['ratios'] for i in ids],dtype=torch.float32)
        model.fit_scaling(ratios)
    return model


def fit_one(data,mask,kind,seed,device,epochs=nets.EPOCHS):
    require(1<=epochs<=nets.EPOCHS,'Incorrect epoch count')
    begin=time.monotonic()
    ids,labels,weight=subset(data.records,mask,kind)
    m=setup(kind,data.records,ids,seed).to(device)
    opt=fit.optimizer_for(m)
    eta=[g['lr'] for g in opt.param_groups]
    permutation=np.random.default_rng(seed+1009*mask)
    generator=torch.Generator().manual_seed(seed+8191*mask)
    y=torch.as_tensor(labels,dtype=torch.float32)
    w=torch.as_tensor(weight,dtype=torch.float32)
    history=[]
    for epoch in range(epochs):
        factor=min(1.,(epoch+1)/3)*(.08+.92*(1+math.cos(math.pi*epoch/epochs))/2)
        for group,rate in zip(opt.param_groups,eta,strict=True):
            group['lr']=rate*factor
        m.train()
        loss_total=torch.zeros((),device=device)
        correct=torch.zeros((),device=device)
        order=permutation.permutation(len(ids))
        batches=np.array_split(order,math.ceil(len(ids)/nets.BATCH))
        for j in batches:
            x=data.batch(ids[j],kind,device,generator)
            label=y[j].to(device)
            weights=w[j].to(device)
            opt.zero_grad(set_to_none=True)
            loss,value=nets.objective(m,x,label,weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),3.,foreach=False)
            opt.step()
            if kind=='V':
                m.project()
            loss_total+=loss.detach()*len(j)
            correct+=((value.detach()>=0)==label).sum()
        mean=loss_total.item()/len(ids)
        require(math.isfinite(mean),'Nonfinite training objective')
        history.append([epoch+1,mean,int(correct.item())])
    m.cpu().eval()
    require(all(torch.isfinite(a).all().item() for a in m.state_dict().values()),
            'Invalid model state')
    result=dict(kind=kind,seed=seed,mask=mask,device=device,indices=ids.tolist(),
                effective=designs.effective(weight),history=history,
                parameters=sum(p.numel() for p in m.parameters()),seconds=time.monotonic()-begin)
    return m,result


def write_fit(base,model,result):
    pt=base.with_suffix('.pt')
    tmp=base.with_suffix('.pending')
    require(not pt.is_symlink() and not tmp.is_symlink() and
            not base.with_suffix('.json').exists(),'Earlier fit must not be replaced')
    with tmp.open('wb') as f:
        torch.save(model.state_dict(),f)
    tmp.replace(pt)
    write_json(base.with_suffix('.json'),dict(result,model=digest(pt)))


def verify_fit(base,records,mask,kind,seed,device,epochs=nets.EPOCHS):
    doc=base.with_suffix('.json')
    pt=base.with_suffix('.pt')
    require(not doc.is_symlink() and not pt.is_symlink() and doc.stat().st_size<1_000_000 and
            pt.stat().st_size<5_000_000,'Bad model files')
    row=read(doc)
    require((row['mask'],row['kind'],row['seed'],row['device'])==(mask,kind,seed,device)
            and digest(pt)==row['model'],'Mismatched checkpoint')
    ids,y,w=subset(records,mask,kind)
    require(row['indices']==ids.tolist() and abs(row['effective']-designs.effective(w))<1.e-9,
            'Different fit subjects or weighting')
    history=row['history']
    require(len(history)==epochs and all(ep==i and math.isfinite(loss) and loss>=0
            and type(hits)==int and 0<=hits<=len(y) for i,(ep,loss,hits) in enumerate(history,1)),
            'Incorrect training log')
    return dict(record=digest(doc),weights=row['model'])


def load(base,kind,proof):
    path=base.with_suffix('.pt')
    require(not path.is_symlink() and path.stat().st_size<5_000_000 and
            digest(path)==proof['weights'] and digest(base.with_suffix('.json'))==proof['record'],
            'Different sealed weights')
    model=nets.model(kind)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    require(all(torch.isfinite(v).all().item() for v in model.state_dict().values()),
            'Nonfinite saved model')
    if kind=='V':
        require((model.regional.weight>=0).all().item(),'Negative anatomical coefficient')
    return model.cpu().eval()


def keys():
    for mask in designs.SPLITS:
        for seed in nets.SEEDS:
            for arm in nets.ARMS:
                yield mask,arm,seed


def name(mask,kind,seed):
    require(mask in designs.SPLITS and kind in nets.ARMS and seed in nets.SEEDS,'Unknown fit')
    return f'{mask}-{kind}-{seed}'


def audit(root,out,records,device):
    require(method(root,device)==read(out/'method.json') and N_FITS==84,'Changed method')
    proofs={}
    for m,kind,s in keys():
        key=name(m,kind,s)
        proofs[key]=verify_fit(out/key,records,m,kind,s,device)
    require(len(proofs)==N_FITS and set(proofs)=={p.stem for p in out.glob('*.pt')},
            'Incomplete training')
    return proofs


def controls(data):
    return {str(mask):{kind:designs.fit_control(data.records,data.features,mask,kind)
                       for kind in designs.CONTROLS} for mask in designs.SPLITS}


def train(root,out,device):
    torch.set_num_threads(2)
    records=prep.validate(root,verify=False)
    private(out)
    require(not out.is_symlink() and not (out/'lock.json').exists(),'Use a separate training run')
    meta=out/'method.json'
    if not meta.exists():
        write_json(meta,method(root,device))
    require(read(meta)==method(root,device),'Do not mix methods or devices')
    data=Data(root,records)
    control=controls(data)
    path=out/'controls.json'
    if path.exists():
        require(read(path)==control,'Control results changed')
    else:
        write_json(path,control)
    print('Locked group assignments. Control fits',sum(map(len,control.values())),flush=True)
    for j,(m,kind,s) in enumerate(keys(),1):
        base=out/name(m,kind,s)
        if not base.with_suffix('.json').is_file():
            net,row=fit_one(data,m,kind,s,device)
            write_fit(base,net,row)
            del net
            print(f"L1 · fit {j}/{N_FITS} · {kind} · seed {s} · {row['seconds']:.1f} s",flush=True)
        verify_fit(base,records,m,kind,s,device)
    proofs=audit(root,out,records,device)
    outputs={'method':digest(meta),'fits':proofs,'controls':digest(path)}
    if (out/'complete.json').exists():
        require(read(out/'complete.json')==outputs,'Earlier fit receipt changed')
    else:
        write_json(out/'complete.json',outputs)
    print('L1 training complete. No withheld group performance computed.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--device',choices=('mps','cpu'),default='cpu')
    cli.add_argument('--repeat',action='store_true')
    args=cli.parse_args()
    train(args.root,args.root/(FOLDER+('-repeat' if args.repeat else '')),args.device)
