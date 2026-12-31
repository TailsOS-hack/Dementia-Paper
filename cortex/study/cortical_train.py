"""WHV-L18. Fit both 3D models on common support with matching optimizer inputs."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from cortex.study import (center_train as base, center_networks as nets, center_sampling as design,
                          cortical_input as data, cortical_audit as audit, cortical_models as models)
from cortex.study.brainlat_release import packed, sha, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


N = 42


def keys():
    plan = [(m,k,s) for m in design.SPLITS for s in nets.SEEDS for k in models.ARMS]
    require(len(set(plan)) == len(plan) == N and nets.EPOCHS == 36 and nets.BATCH == 8
            and nets.SEEDS == (101,307,809), 'Matched schedule changed')
    return plan


def name(mask, choice, seed):
    require((mask,choice,seed) in keys(), 'Unknown training key')
    return f'{mask}-{choice}-{seed}'


def folder(root, repeat=False):
    out = root/data.FOLDER/('repeat' if repeat else 'first')
    require(not out.is_symlink() and not out.parent.is_symlink(), 'Linked training directory')
    return out


def combine(row, entry):
    require(row['i'] == entry['i'] and (entry['reason']=='upstream') == (not row['accepted']),
            'Paired assignment error')
    if not row['accepted']:
        require('tensor' not in row and entry['data'] is None, 'Rejected input available')
        return row
    if entry['reason']:
        require(entry['reason'] in data.REASONS and entry['data'] is None, 'Unknown failure')
        return dict(i=row['i'],origin=row['origin'],accepted=False,
                    stage='cortical',failure=entry['reason'])
    values = entry['data']['native']['shares']
    require(len(values)==3 and all(0 < v <= 1 for v in values) and sum(values[:2]) <= 1
            and 0.5 <= values[-1] and entry['source']==row['tensor'], 'Invalid regional input')
    return dict(row, cortical=values)


def records(root):
    original, entries = data.verify(root)
    receipt = root/data.FOLDER/'input-check.json'
    require(receipt.is_file() and not receipt.is_symlink(), 'Missing separate field audit')
    proof = read(receipt)
    rows = [combine(r,e) for r,e in zip(original,entries,strict=True)]
    counts = proof['counts']
    a,b = sum(x['accepted'] for x in rows),sum(x['accepted'] for x in original)
    require(proof['method'] == digest(Path(audit.__file__)) and
            proof['source'] == digest(root/data.INPUT/'index.json') and
            a == counts['checked'] and counts.get('withheld',0) == b-a and
            counts.get('unavailable',0) == len(rows)-b and len(rows)==281,
            'Field audit and eligibility do not agree')
    for m in design.SPLITS:
        design.partition(rows,m)
    return rows


def identity(root, rows):
    return dict(study='WHV-L18', cohort=sha(packed(rows)), training=digest(Path(__file__)),
                source=digest(root/data.FOLDER/'input-check.json'), protocol=digest(data.PLAN),
                previous=base.method(root,'mps'), modules={m.__name__:digest(Path(m.__file__))
                for m in (base, data, audit, models, nets, design)}, fits=N)


def one(batch, mask, choice, seed, device, epochs=nets.EPOCHS):
    require((mask,choice,seed) in keys() and 1<=epochs<=nets.EPOCHS, 'Unknown training settings')
    start = time.monotonic()
    ids, labels, b = base.subset(batch.records,mask,'V')
    shares = torch.tensor([[batch.records[i]['cortical'][0]] for i in ids],dtype=torch.float32)
    m = models.initialize(choice,batch.records,ids,seed).to(device)
    opt = base.fit.optimizer_for(m)
    rates = [group['lr'] for group in opt.param_groups]
    order_rng = np.random.default_rng(seed+1009*mask)
    noise_rng = torch.Generator().manual_seed(seed+8191*mask)
    y = torch.as_tensor(labels,dtype=torch.float32)
    w = torch.as_tensor(b,dtype=torch.float32)
    history, trace = [], []
    for epoch in range(epochs):
        factor = min(1.,(epoch+1)/3)*(.08+.92*(1+math.cos(math.pi*epoch/epochs))/2)
        for group, rate in zip(opt.param_groups,rates,strict=True):
            group['lr'] = rate*factor
        m.train()
        loss_total = torch.zeros((),device=device)
        correct = torch.zeros((),device=device)
        order = order_rng.permutation(len(ids))
        batches = np.array_split(order, math.ceil(len(ids)/nets.BATCH))
        outputs = []
        for j in batches:
            x = batch.batch(ids[j], 'V', device, noise_rng)
            label, weights = y[j].to(device), w[j].to(device)
            opt.zero_grad(set_to_none=True)
            value, local = m.reduced((x,shares[j].to(device)))
            bce = torch.nn.functional.binary_cross_entropy_with_logits
            loss = bce(value,label,weight=weights)+.25*bce(local,label,weight=weights)
            outputs.append(torch.stack((value.detach(),local.detach()),1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),3.,foreach=False)
            opt.step()
            m.project()
            loss_total += loss.detach()*len(j)
            correct += ((value.detach()>=0)==label).sum()
        mean = loss_total.item()/len(ids)
        pred = torch.cat(outputs).cpu().numpy()
        require(math.isfinite(mean) and pred.shape==(len(ids),2) and np.isfinite(pred).all()
                and int(correct.item())==int(((pred[:,0]>=0)==labels[order]).sum()),
                'Incomplete optimizer trace')
        history.append([epoch+1, mean, int(correct.item())])
        trace.append(dict(order=sha(packed(order.tolist())),
                          noise=sha(noise_rng.get_state().numpy().tobytes()), logits=pred.tolist()))
    models.valid(m.cpu())
    result = dict(kind=choice,seed=seed,mask=mask,device=device,indices=ids.tolist(),
                  effective=design.effective(b),weights=w.tolist(),history=history,trace=trace,
                  parameters=sum(p.numel() for p in m.parameters()),seconds=time.monotonic()-start)
    return m,result


def load(path, choice, proof):
    pt, doc = path.with_suffix('.pt'),path.with_suffix('.json')
    require(not pt.is_symlink() and not doc.is_symlink() and pt.stat().st_size<5_000_000 and
            proof['weights']==digest(pt) and proof['record']==digest(doc) and
            read(doc)['kind']==choice, 'Saved paired model changed')
    model = models.Cortical(choice)
    model.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True),strict=True)
    return models.valid(model)


def validate_one(out, rows, key):
    mask, choice, seed = key
    path = out/name(*key)
    pt, doc = path.with_suffix('.pt'),path.with_suffix('.json')
    require(not pt.is_symlink() and not doc.is_symlink() and doc.stat().st_size<2_000_000,
            'Unexpected checkpoint')
    record = read(doc)
    proof = dict(weights=record['model'],record=digest(doc))
    m = load(path,choice,proof)
    ids, _, w = base.subset(rows,mask,'V')
    original = models.initialize(choice,rows,ids,seed)
    require((record['mask'],record['kind'],record['seed'],record['device']) == (*key,'mps') and
            record['parameters']==sum(p.numel() for p in m.parameters()) and
            record['indices']==ids.tolist() and record['weights']==w.astype('f').tolist() and
            record['effective']==design.effective(w) and len(record['trace'])==len(record['history'])
            ==nets.EPOCHS and torch.equal(m.centre,original.centre)
            and torch.equal(m.spread,original.spread), 'Unpaired training record')
    return proof


def complete(root, rows, repeat):
    out = folder(root, repeat)
    require(read(out/'method.json') == identity(root,rows) and
            read(out/'controls.json') == models.fit_controls(rows), 'Changed training recipe')
    receipts = {name(*key):validate_one(out,rows,key) for key in keys()}
    expected = {k+ext for k in receipts for ext in ('.pt','.json')}
    names = {p.name for p in out.iterdir()}
    require((names-{'method.json','controls.json','complete.json'})==expected and
            not any(p.is_symlink() for p in out.iterdir()), 'Incomplete or extra checkpoint')
    return dict(method=digest(out/'method.json'),controls=digest(out/'controls.json'),fits=receipts)


def checked(root, rows, repeat):
    proof = complete(root,rows,repeat)
    require(proof==read(folder(root,repeat)/'complete.json'), 'Changed completion receipt')
    return proof


def train(root, repeat=False):
    torch.set_num_threads(2)
    require(torch.backends.mps.is_available(), 'Original training device required')
    rows = records(root)
    if repeat:
        checked(root,rows,False)
    out = folder(root,repeat)
    private(out)
    require(not (out/'complete.json').exists(), 'Use the verification command on completed fits')
    store(out/'method.json',packed(identity(root,rows)))
    store(out/'controls.json',packed(models.fit_controls(rows)))
    batch = base.Data(root,rows)
    for i,key in enumerate(keys(),1):
        path = out/name(*key)
        require(not any(path.with_suffix(ext).is_symlink() for ext in ('.pt','.pending','.next','.json')),
                'Checkpoint is a link')
        if not path.with_suffix('.json').exists():
            model, doc = one(batch,*key,'mps')
            base.write_fit(path,model,doc)
            del model
        validate_one(out,rows,key)
        seconds = read(path.with_suffix('.json'))['seconds']
        print(f'L18 · paired fits {i} of {N} · {seconds:.1f} s',flush=True)
    require(rows == records(root), 'Input changed while training')
    store(out/'complete.json',packed(complete(root,rows,repeat)))
    print('L18 · all paired fits and training trajectories recorded')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--repeat',action='store_true')
    args = cli.parse_args()
    train(args.root,args.repeat)
